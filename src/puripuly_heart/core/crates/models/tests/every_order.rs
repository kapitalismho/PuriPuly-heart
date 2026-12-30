use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use puripuly_base::{Failure, FailureCategory};
use puripuly_models::machine::{Effect, End, Event, Found, Job, Machine, Partial, Status, Step};
use puripuly_models::{Package, Package::*};

const LIMIT: usize = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outside {
    Works { stopping: bool },
    IsAsked,
    Removes,
}

#[derive(Clone, Debug)]
struct World {
    machine: Machine,
    checks: BTreeSet<Package>,
    outside: BTreeMap<Package, Outside>,
    waiting: BTreeSet<Package>,
    users: BTreeSet<Package>,
    closing: bool,
}

fn failure() -> Arc<Failure> {
    Arc::new(Failure::new("a", "b", "c", FailureCategory::Unavailable))
}

fn share(one: Package, other: Package) -> bool {
    one == other || one != SpeechCuda && other != SpeechCuda
}

impl World {
    fn new(packages: &[Package]) -> Self {
        Self {
            machine: Machine::new(packages.iter().copied()),
            checks: packages.iter().copied().collect(),
            outside: BTreeMap::new(),
            waiting: BTreeSet::new(),
            users: BTreeSet::new(),
            closing: false,
        }
    }

    fn next(&self, event: &Event) -> Option<Self> {
        let mut world = self.clone();
        let status = |package: &Package| self.machine.snapshot().of(*package).status;
        match event {
            Event::Checked(package, _) => world.checks.remove(package).then_some(())?,
            Event::Progress(package, _) => {
                matches!(self.outside.get(package), Some(Outside::Works { .. })).then_some(())?;
            }
            Event::Ended(package, _, end) => match world.outside.remove(package)? {
                Outside::Works { stopping } if stopping || *end != End::Stopped => {}
                _ => return None,
            },
            Event::Released(package, _) => {
                (world.outside.remove(package)? == Outside::IsAsked).then_some(())?;
            }
            Event::Removed(package, ..) => {
                (world.outside.remove(package)? == Outside::Removes).then_some(())?;
            }
            Event::Close if self.closing => return None,
            _ => {}
        }
        let accepted = self.machine.accepts(event).is_ok();
        if let Event::Cancel(package) = event
            && matches!(status(package), Status::Downloading { .. })
            && !matches!(
                self.outside.get(package),
                Some(Outside::Works { stopping: true })
            )
        {
            assert!(accepted, "nobody can stop {package:?} in {self:?}");
        }
        if !accepted {
            return None;
        }
        match event {
            Event::Obtain(package) | Event::Work(package, _) | Event::Delete(package) => {
                world.waiting.insert(*package);
            }
            Event::Close => world.closing = true,
            _ => {}
        }
        if let Event::Work(package, _) = event {
            world.users.insert(*package);
        }
        for effect in world.machine.on_event(event.clone()) {
            world.does(&effect, event);
        }
        world.holds(event);
        Some(world)
    }

    fn does(&mut self, effect: &Effect, event: &Event) {
        let context = format!("{effect:?} after {event:?}");
        let alone = |world: &Self, package: Package| {
            assert!(!world.closing, "{context}");
            let others = world.outside.keys();
            let others: Vec<_> = others.filter(|other| share(**other, package)).collect();
            assert!(others.is_empty(), "two writers: {context}");
        };
        match effect {
            Effect::Check(package) => assert!(self.checks.insert(*package), "{context}"),
            Effect::Start(package, _) => {
                alone(self, *package);
                let work = Outside::Works { stopping: false };
                self.outside.insert(*package, work);
            }
            Effect::Stop(package, partial) => {
                let for_good = matches!(event, Event::Cancel(_) | Event::Abandon(_));
                assert_eq!(*partial == Partial::Discard, for_good, "{context}");
                let before = self
                    .outside
                    .insert(*package, Outside::Works { stopping: true });
                assert_eq!(
                    before,
                    Some(Outside::Works { stopping: false }),
                    "{context}"
                );
            }
            Effect::AskRelease(package) => {
                alone(self, *package);
                self.outside.insert(*package, Outside::IsAsked);
            }
            Effect::Remove(package) => {
                assert_eq!(*event, Event::Released(*package, Ok(())));
                self.outside.insert(*package, Outside::Removes);
            }
            Effect::Settle(package, _) => {
                assert!(self.waiting.remove(package), "nobody waits: {context}");
                let users = self.users.remove(package);
                let let_go = matches!(event, Event::Pause(_) | Event::Abandon(_));
                assert!(!(users && let_go), "the user's own work: {context}");
            }
        }
    }

    fn holds(&self, event: &Event) {
        let quiet = self.checks.is_empty() && self.outside.is_empty();
        assert!(
            !quiet || self.waiting.is_empty(),
            "someone waits forever after {event:?}: {self:?}"
        );
        if self.closing {
            assert!(self.outside.values().all(|outside| matches!(
                outside,
                Outside::Works { stopping: true } | Outside::Removes | Outside::IsAsked
            )));
        }
        if self.machine.is_closed() {
            assert!(self.checks.is_empty() && self.waiting.is_empty());
        }
        if let Event::Ended(package, Found::Whole, _) = event
            && !self.outside.contains_key(package)
            && !self.waiting.contains(package)
        {
            assert_eq!(
                self.machine.snapshot().of(*package).status,
                Status::Installed
            );
        }
        if let Event::Cancel(package) = event {
            assert!(!self.waiting.contains(package), "{package:?} still waits");
        }
        if let Event::Pause(package) | Event::Abandon(package) = event
            && !self.users.contains(package)
        {
            let goes_on = Some(&Outside::Works { stopping: false });
            assert_ne!(self.outside.get(package), goes_on, "{package:?} goes on");
        }
    }
}

fn explore(packages: &[Package]) {
    let mut events = vec![Event::Close, Event::Refresh];
    for package in packages.iter().copied() {
        events.extend([
            Event::Obtain(package),
            Event::Work(package, Job::Fetch { source: None }),
            Event::Cancel(package),
            Event::Pause(package),
            Event::Abandon(package),
            Event::Damaged(package),
            Event::Delete(package),
            Event::Checked(package, Found::Missing),
            Event::Checked(package, Found::Whole),
            Event::Progress(package, Step::Preparing),
            Event::Ended(package, Found::Whole, End::Whole),
            Event::Ended(package, Found::Missing, End::Stopped),
            Event::Ended(package, Found::Missing, End::Failed(failure())),
            Event::Released(package, Ok(())),
            Event::Released(package, Err(failure())),
            Event::Removed(package, Found::Missing, Ok(())),
        ]);
    }
    let first = World::new(packages);
    let key = |world: &World| {
        let mut hasher = DefaultHasher::new();
        format!("{world:?}").hash(&mut hasher);
        hasher.finish()
    };
    let mut known = HashSet::from([key(&first)]);
    let mut queue = VecDeque::from([first]);
    while let Some(world) = queue.pop_front() {
        for next in events.iter().filter_map(|event| world.next(event)) {
            if known.insert(key(&next)) {
                assert!(known.len() < LIMIT, "not every order was tried");
                queue.push_back(next);
            }
        }
    }
    println!("{packages:?}: {} states", known.len());
}

#[test]
fn two_models_of_one_folder_hold_in_every_order() {
    explore(&[Kanaria, GemmaE4b]);
}

#[test]
fn a_model_and_a_runtime_hold_in_every_order() {
    explore(&[GemmaE4b, SpeechCuda]);
}
