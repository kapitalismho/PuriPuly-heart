use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use puripuly_base::Time;
use puripuly_gemma::machine::{
    Effect, Event, Examined, Job, JobId, LINGER_MS, Machine, SLOTS, SlotId, Wanted,
};
use puripuly_gemma::slot::{Heard, Task, View};
use puripuly_gemma::{Model, Prefix, Reason, Route, Selection, Trouble};
use puripuly_models::Package;

const DRAIN: usize = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Want(Choice, char),
    Unwant(bool),
    Cancel,
    Vacate(Package),
    Close,
    Ask(Choice, char),
    Preview(char),
    Withdraw,
    WithdrawFirst,
    WorkDone,
    WorkFails,
    Ready,
    Dies,
    Admits(SlotId),
    Finishes(SlotId),
    Refuses(SlotId),
    Loses(SlotId),
    Leaves(SlotId),
    Sees(SlotId),
    CannotSee(SlotId),
    Wait(u64),
    ToNextWake,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Choice {
    Cpu,
    Gpu,
    Large,
}

impl Choice {
    fn selection(self) -> Selection {
        match self {
            Self::Cpu => Selection::cpu(),
            Self::Gpu => Selection::gpu(Model::E4b, "auto"),
            Self::Large => Selection::gpu(Model::Moe26b, "auto"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    Model,
    Gpu,
    Cuda,
}

#[derive(Clone, Debug, PartialEq)]
struct Posted {
    number: i64,
    admitted: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Place {
    talk: Option<Task>,
    look: bool,
    posted: Option<Posted>,
    last: Option<i64>,
    holds: Option<Arc<Prefix>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Child {
    selection: Selection,
    route: Route,
    ready: bool,
    killed: bool,
    places: [Place; SLOTS],
}

#[derive(Clone, Debug)]
struct World {
    now: Time,
    cuda: bool,
    machine: Machine,
    work: Option<Work>,
    download: Option<Package>,
    model: Option<Package>,
    vacating: Vec<Package>,
    child: Option<Child>,
    jobs: BTreeMap<JobId, Job>,
    asked: u64,
    posted: i64,
    preparing: bool,
    closed: bool,
    trail: Vec<Input>,
}

fn prefix(name: char) -> Arc<Prefix> {
    Arc::new(Prefix {
        source: "ko".into(),
        target: "en".into(),
        system: name.to_string().into(),
    })
}

fn uses_slot(task: &Task) -> bool {
    !matches!(task, Task::Template(_))
}

impl World {
    fn new(cuda: bool) -> Self {
        Self {
            now: Time(1),
            cuda,
            machine: Machine::default(),
            work: None,
            download: None,
            model: None,
            vacating: Vec::new(),
            child: None,
            jobs: BTreeMap::new(),
            asked: 0,
            posted: 0,
            preparing: false,
            closed: false,
            trail: Vec::new(),
        }
    }

    fn key(&self, text: &mut String) -> u64 {
        text.clear();
        let trail = Vec::new();
        let world = Self {
            trail,
            ..self.clone()
        };
        write!(text, "{world:?}").unwrap();
        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        hasher.finish()
    }

    fn place(&mut self, slot: SlotId) -> Option<&mut Place> {
        let child = self.child.as_mut().filter(|child| !child.killed)?;
        Some(&mut child.places[slot])
    }

    fn ask(&mut self, choice: Choice, name: char, preview: bool) -> Option<Event> {
        if self.asked == 5 || self.closed {
            return None;
        }
        let job = Job {
            id: self.asked,
            selection: choice.selection(),
            prefix: prefix(name),
            preview,
        };
        self.asked += 1;
        self.jobs.insert(job.id, job.clone());
        Some(Event::Ask(job))
    }

    fn finished(&mut self) -> Option<Work> {
        self.download = None;
        self.work.take()
    }

    fn hear(&mut self, slot: SlotId, heard: Heard) -> Option<Event> {
        let place = self.place(slot)?;
        place.talk.take()?;
        Some(Event::Heard(slot, heard))
    }

    fn event(&mut self, input: Input) -> Option<Event> {
        Some(match input {
            Input::Want(..) | Input::Close if self.closed => return None,
            Input::Want(choice, name) => {
                self.preparing = true;
                Event::Want(Wanted {
                    selection: choice.selection(),
                    prefix: prefix(name),
                    download: true,
                })
            }
            Input::Unwant(linger) => Event::Unwant { linger },
            Input::Cancel => Event::Cancel,
            Input::Vacate(package) => {
                if self.vacating.contains(&package) {
                    return None;
                }
                self.vacating.push(package);
                Event::Vacate(package)
            }
            Input::Close => {
                self.closed = true;
                Event::Close
            }
            Input::Ask(choice, name) => self.ask(choice, name, false)?,
            Input::Preview(name) => self.ask(Choice::Gpu, name, true)?,
            Input::Withdraw => Event::Withdraw(self.jobs.pop_last()?.0),
            Input::WithdrawFirst if self.jobs.len() > 1 => {
                Event::Withdraw(self.jobs.pop_first()?.0)
            }
            Input::WithdrawFirst => return None,
            Input::WorkDone => match self.finished()? {
                Work::Model => Event::Fetched(Ok(())),
                Work::Gpu if self.cuda => Event::Examined(Ok(Examined::RunsCuda)),
                Work::Gpu => Event::Examined(Ok(Examined::VulkanOnly)),
                Work::Cuda => Event::CudaFetched(Ok(true)),
            },
            Input::WorkFails => match self.finished()? {
                Work::Model => Event::Fetched(Err(Trouble::NotReady)),
                Work::Gpu => Event::Examined(Err(Trouble::UnknownGpu)),
                Work::Cuda => Event::CudaFetched(Err(Trouble::NotReady)),
            },
            Input::Ready => {
                let child = self.child.as_mut()?;
                if child.ready || child.killed {
                    return None;
                }
                child.ready = true;
                Event::Started
            }
            Input::Dies => {
                self.child.take()?;
                Event::Gone(Trouble::Exited(None))
            }
            Input::Admits(slot) => {
                let posted = self.place(slot)?.posted.as_mut()?;
                if std::mem::replace(&mut posted.admitted, true) {
                    return None;
                }
                let number = posted.number;
                self.place(slot)?.last = Some(number);
                return None;
            }
            Input::Finishes(slot) => {
                let place = self.place(slot)?;
                let heard = match place.talk.as_ref()? {
                    Task::Restore(_) => Heard::Absent,
                    Task::Prime(prefix) => {
                        place.holds = Some(prefix.clone());
                        Heard::Done
                    }
                    Task::Save(_) | Task::Template(_) => Heard::Done,
                    Task::Complete(_) => Heard::Answered(Ok(Arc::default())),
                };
                if let Some(posted) = place.posted.take() {
                    place.last = Some(posted.number);
                }
                self.hear(slot, heard)?
            }
            Input::Refuses(slot) => {
                let place = self.place(slot)?;
                match place.talk.as_ref()? {
                    Task::Complete(_) => {
                        place.holds = None;
                        if let Some(posted) = place.posted.as_mut() {
                            posted.admitted = true;
                            place.last = Some(posted.number);
                        }
                    }
                    _ => place.posted = None,
                }
                self.hear(slot, Heard::Refused(Trouble::Status(500)))?
            }
            Input::Loses(slot) => {
                if let Some(posted) = self.place(slot)?.posted.as_mut() {
                    posted.admitted = true;
                    let number = posted.number;
                    self.place(slot)?.last = Some(number);
                }
                self.hear(slot, Heard::Lost(Trouble::Transport("timeout")))?
            }
            Input::Leaves(slot) => {
                let place = self.place(slot)?;
                if place.talk.is_some() {
                    return None;
                }
                place.posted.take()?;
                return None;
            }
            Input::Sees(slot) | Input::CannotSee(slot) => {
                let place = self.place(slot)?;
                if !std::mem::take(&mut place.look) {
                    return None;
                }
                let running = place.posted.as_ref().filter(|posted| posted.admitted);
                let view = match (input, running) {
                    (Input::CannotSee(_), _) => View::Unreadable,
                    (_, Some(posted)) => View::Busy {
                        task: Some(posted.number),
                    },
                    (_, None) => View::Idle { task: place.last },
                };
                Event::Seen(slot, view)
            }
            Input::Wait(milliseconds) => {
                self.now = self.now.after(milliseconds);
                Event::Tick
            }
            Input::ToNextWake => {
                self.now = self.machine.next_wake()?;
                Event::Tick
            }
        })
    }

    fn next(&self, input: Input) -> Option<Self> {
        let mut world = self.clone();
        world.trail.push(input);
        let quiet = matches!(input, Input::Admits(_) | Input::Leaves(_));
        match world.event(input) {
            Some(event) => world.apply(event),
            None if quiet && world.child != self.child => {}
            None => return None,
        }
        world.check(input);
        Some(world)
    }

    fn apply(&mut self, event: Event) {
        let trail = self.trail.clone();
        for effect in self.machine.on_event(self.now, event) {
            match effect {
                Effect::Fetch { model, download } => {
                    assert!(self.work.is_none() && self.child.is_none(), "{trail:?}");
                    self.work = Some(Work::Model);
                    self.model = Some(model.package());
                    self.download = download.then(|| model.package());
                }
                Effect::Examine => self.work = Some(Work::Gpu),
                Effect::FetchCuda { download } => {
                    self.work = Some(Work::Cuda);
                    self.download = download.then_some(Package::LlamaCuda);
                }
                Effect::DropWork { download, for_good } => {
                    assert!(self.work.take().is_some(), "{trail:?}");
                    assert_eq!(
                        download,
                        self.download.take(),
                        "{trail:?}: another download"
                    );
                    let cancelled = trail.last() == Some(&Input::Cancel);
                    assert_eq!(for_good, cancelled, "{trail:?}");
                }
                Effect::Start(route) => {
                    assert!(self.child.is_none(), "{trail:?}: two servers");
                    assert!(self.work.is_none(), "{trail:?}");
                    self.child = Some(Child {
                        selection: self.machine.setup().expect("a setup").clone(),
                        route,
                        ready: false,
                        killed: false,
                        places: Default::default(),
                    });
                }
                Effect::Kill => {
                    let child = self.child.as_mut().expect("a server to end");
                    assert!(!child.killed, "{trail:?}: ended twice");
                    child.killed = true;
                    for place in &mut child.places {
                        *place = Place::default();
                    }
                }
                Effect::Do(slot, task) => self.start(slot, task),
                Effect::HangUp(slot) => {
                    let place = self.place(slot).expect("a slot");
                    place.talk = None;
                    place.look = false;
                    if place.posted.as_ref().is_some_and(|posted| !posted.admitted) {
                        panic!("{trail:?}: left before the server had the request");
                    }
                }
                Effect::Look(slot) => {
                    let place = self.place(slot).expect("a slot");
                    assert!(!place.look, "{trail:?}: looks twice at once");
                    place.look = true;
                }
                Effect::Answer(job, _) => {
                    let known = self.jobs.remove(&job);
                    assert!(known.is_some(), "{trail:?}: {job} has its answer already");
                }
                Effect::Prepared(Err(Trouble::Superseded)) => {}
                Effect::Prepared(_) => {
                    assert!(std::mem::take(&mut self.preparing), "{trail:?}");
                }
                Effect::Vacated(package, free) => {
                    let asked = self.vacating.iter().position(|asked| *asked == package);
                    self.vacating.remove(asked.expect("somebody who asked"));
                    assert!(!(free && self.uses(package)), "{trail:?}: still in use");
                }
                Effect::Recovered { .. } => {}
            }
        }
    }

    fn start(&mut self, slot: SlotId, task: Task) {
        let trail = self.trail.clone();
        self.posted += i64::from(uses_slot(&task));
        let number = self.posted;
        let job = match &task {
            Task::Template(job) | Task::Complete(job) => Some(
                self.jobs
                    .get(job)
                    .expect("a job somebody waits for")
                    .clone(),
            ),
            _ => None,
        };
        let child = self.child.as_mut().expect("a server");
        assert!(child.ready && !child.killed, "{trail:?}");
        let place = &mut child.places[slot];
        assert!(place.talk.is_none(), "{trail:?}: slot {slot} is in use");
        assert!(
            place.posted.is_none(),
            "{trail:?}: slot {slot} may still run a cancelled request"
        );
        if let Some(job) = job {
            assert_eq!(place.holds.as_ref(), Some(&job.prefix), "{trail:?}");
            assert_eq!(child.selection, job.selection, "{trail:?}");
        } else if !matches!(task, Task::Save(_)) {
            place.holds = None;
        }
        if uses_slot(&task) {
            place.posted = Some(Posted {
                number,
                admitted: false,
            });
        }
        place.talk = Some(task);
        let busy = child
            .places
            .iter()
            .filter(|place| place.talk.is_some() || place.posted.is_some())
            .count();
        let at_once = if child.route == Route::Cpu { 1 } else { 2 };
        assert!(busy <= at_once, "{trail:?}: {busy} at once");
    }

    fn uses(&self, package: Package) -> bool {
        let child = self.child.as_ref();
        if package == Package::LlamaCuda {
            return child.is_some_and(|child| child.route == Route::Cuda)
                || self.work == Some(Work::Cuda);
        }
        child.is_some_and(|child| child.selection.model().package() == package)
            || self.work.is_some() && self.model == Some(package)
    }

    fn check(&self, input: Input) {
        let trail = &self.trail;
        let wake = self.machine.next_wake();
        if input == Input::ToNextWake {
            assert!(wake.is_none_or(|wake| wake > self.now), "{trail:?}: spins");
        }
        let alive = self.child.as_ref().is_some_and(|child| !child.killed);
        let wanted = self.machine.wanted().is_some() || !self.jobs.is_empty();
        if !wanted {
            assert!(self.work.is_none(), "{trail:?}: fetches for nobody");
            let end = self.now.after(LINGER_MS);
            assert!(
                !alive || wake.is_some_and(|wake| wake <= end),
                "{trail:?}: an unused server stays"
            );
        }
        if matches!(input, Input::Unwant(false) | Input::Close) {
            assert!(!alive, "{trail:?}: a released server stays");
            assert!(self.jobs.is_empty(), "{trail:?}");
        }
        for package in &self.vacating {
            assert!(self.uses(*package), "{trail:?}: {package:?} is free");
            assert!(!alive, "{trail:?}: nobody ends the server");
        }
        if self.machine.progress() == puripuly_gemma::machine::Progress::Off {
            assert!(self.child.is_none(), "{trail:?}: off with a server");
            assert!(
                self.jobs.is_empty(),
                "{trail:?}: a request waits for nothing"
            );
        }
        assert_eq!(self.preparing, self.machine.is_preparing(), "{trail:?}");
    }

    fn drain(mut self) {
        let slots = || 0..SLOTS;
        for _ in 0..DRAIN {
            if self.jobs.is_empty() && !self.preparing && self.vacating.is_empty() {
                return;
            }
            let killed = self.child.as_ref().is_some_and(|child| child.killed);
            let moves = [Input::WorkDone, Input::Ready]
                .into_iter()
                .chain(killed.then_some(Input::Dies))
                .chain(slots().map(Input::Leaves))
                .chain(slots().map(Input::Sees))
                .chain(slots().map(Input::Finishes))
                .chain([Input::ToNextWake]);
            let next = moves.into_iter().find_map(|input| self.next(input));
            self = next.unwrap_or_else(|| panic!("{:?}: a request hangs", self.trail));
        }
        panic!("{:?}: no answer", self.trail);
    }
}

fn after(cuda: bool, inputs: &[Input]) -> World {
    inputs.iter().fold(World::new(cuda), |world, input| {
        world
            .next(*input)
            .unwrap_or_else(|| panic!("{input:?} after {:?}", world.trail))
    })
}

fn explore(from: World, inputs: &[Input], depth: usize) -> usize {
    let mut text = String::new();
    let mut seen = HashSet::from([from.key(&mut text)]);
    let mut edge = vec![from];
    for _ in 0..depth {
        let mut further = Vec::new();
        for world in edge {
            for input in inputs {
                if let Some(next) = world.next(*input)
                    && seen.insert(next.key(&mut text))
                {
                    next.clone().drain();
                    further.push(next);
                }
            }
        }
        edge = further;
    }
    seen.len()
}

fn on_every_slot(slots: usize, inputs: &[Input], kinds: &[fn(SlotId) -> Input]) -> Vec<Input> {
    let each = (0..slots).flat_map(|slot| kinds.iter().map(move |kind| kind(slot)));
    inputs.iter().copied().chain(each).collect()
}

use Choice::{Cpu, Gpu, Large};
use Input::*;

#[test]
fn starting_changing_and_stopping_in_every_order() {
    let inputs = on_every_slot(
        1,
        &[
            Want(Gpu, 'a'),
            Want(Cpu, 'a'),
            Want(Large, 'a'),
            Unwant(true),
            Unwant(false),
            Cancel,
            Vacate(Package::GemmaE4b),
            Vacate(Package::Gemma26b),
            Vacate(Package::LlamaCuda),
            Close,
            Ask(Gpu, 'a'),
            Withdraw,
            WorkDone,
            WorkFails,
            Ready,
            Dies,
            Wait(4_000),
            ToNextWake,
        ],
        &[Finishes, Refuses, Loses, Leaves, Sees],
    );
    let found = explore(World::new(true), &inputs, 8);
    assert!(found > 5_000, "{found}");
}

#[test]
fn requests_and_cancellations_in_every_order_on_the_gpu() {
    let ready = after(
        false,
        &[
            Want(Gpu, 'a'),
            WorkDone,
            WorkDone,
            Ready,
            Finishes(0),
            Finishes(0),
            Finishes(0),
        ],
    );
    let inputs = on_every_slot(
        2,
        &[
            Ask(Gpu, 'a'),
            Ask(Gpu, 'b'),
            Preview('a'),
            Withdraw,
            WithdrawFirst,
            Dies,
            ToNextWake,
        ],
        &[Admits, Finishes, Refuses, Loses, Leaves, Sees, CannotSee],
    );
    let found = explore(ready, &inputs, 7);
    assert!(found > 20_000, "{found}");
}

#[test]
fn a_cancelled_request_in_every_order_on_the_cpu() {
    let running = after(
        false,
        &[
            Ask(Cpu, 'a'),
            WorkDone,
            Ready,
            Finishes(0),
            Finishes(0),
            Finishes(0),
            Finishes(0),
            Withdraw,
            Ask(Cpu, 'a'),
        ],
    );
    let inputs = on_every_slot(
        2,
        &[
            Want(Cpu, 'b'),
            Unwant(true),
            Ask(Cpu, 'b'),
            Withdraw,
            Dies,
            Wait(100),
            ToNextWake,
        ],
        &[Admits, Finishes, Refuses, Loses, Leaves, Sees, CannotSee],
    );
    let found = explore(running, &inputs, 9);
    assert!(found > 20_000, "{found}");
}

#[test]
fn long_random_runs_answer_everybody() {
    let inputs = on_every_slot(
        SLOTS,
        &[
            Want(Gpu, 'a'),
            Want(Gpu, 'b'),
            Want(Cpu, 'a'),
            Want(Large, 'a'),
            Unwant(true),
            Cancel,
            Vacate(Package::GemmaE4b),
            Vacate(Package::Gemma26b),
            Vacate(Package::LlamaCuda),
            Ask(Gpu, 'a'),
            Ask(Gpu, 'b'),
            Ask(Gpu, 'c'),
            Ask(Gpu, 'd'),
            Ask(Cpu, 'a'),
            Preview('a'),
            Withdraw,
            WithdrawFirst,
            WorkDone,
            WorkDone,
            Ready,
            Ready,
            Dies,
            Wait(4_000),
            ToNextWake,
        ],
        &[
            Admits, Finishes, Finishes, Finishes, Refuses, Loses, Leaves, Sees, Sees, CannotSee,
        ],
    );
    let mut draw = 719_u64;
    for run in 0..1_500 {
        let mut world = World::new(run % 2 == 0);
        for _ in 0..120 {
            draw ^= draw << 13;
            draw ^= draw >> 7;
            draw ^= draw << 17;
            let input = inputs[draw as usize % inputs.len()];
            if let Some(next) = world.next(input) {
                world = next;
            }
            if world.asked == 5 && world.jobs.is_empty() {
                world.asked = 0;
            }
        }
        world.drain();
    }
}

#[test]
fn a_ready_slot_is_taken_before_one_that_still_warms() {
    let warming = after(
        false,
        &[
            Want(Gpu, 'a'),
            WorkDone,
            WorkDone,
            Ready,
            Finishes(0),
            Finishes(0),
            Finishes(0),
            Ask(Gpu, 'a'),
            Finishes(0),
            Ask(Gpu, 'a'),
            Finishes(0),
        ],
    );
    let places = warming.child.expect("a server").places;
    let working = places.map(|place| place.talk.is_some());
    assert_eq!(working, [true, true, false]);
}

#[test]
fn cuda_is_avoided_once_after_a_crash_unless_gemma_was_let_go() {
    let ready = [Ready, Finishes(0), Finishes(0), Finishes(0)];
    let found = [WorkDone, WorkDone, WorkDone];
    for (between, route) in [
        (&[Want(Gpu, 'a')][..], Route::Vulkan),
        (&[Unwant(true), Want(Gpu, 'a')], Route::Vulkan),
        (&[Unwant(true), ToNextWake, Want(Gpu, 'a')], Route::Cuda),
        (&[Unwant(false), Want(Gpu, 'a')], Route::Cuda),
    ] {
        let crash = [&[Want(Gpu, 'a')], &found[..], &ready, &[Dies]].concat();
        let looks = if route == Route::Cuda { 3 } else { 2 };
        let world = after(true, &[&crash[..], between, &found[..looks]].concat());
        assert_eq!(world.child.expect("a server").route, route, "{between:?}");
    }
}

#[test]
fn a_request_that_hangs_on_cuda_moves_gemma_to_vulkan() {
    for hangs in [Withdraw, Loses(0)] {
        let asked = [Ask(Gpu, 'a'), WorkDone, WorkDone, WorkDone, Ready];
        let warmed = [Finishes(0), Finishes(0), Finishes(0), Finishes(0)];
        let mut world = after(true, &[&asked[..], &warmed, &[Admits(0), hangs]].concat());
        let route = |world: &World| world.child.as_ref().map(|child| child.route);
        assert_eq!(route(&world), Some(Route::Cuda), "{hangs:?}");
        while world.child.as_ref().is_some_and(|child| !child.killed) {
            let next = [Sees(0), ToNextWake].into_iter();
            world = next.clone().find_map(|input| world.next(input)).unwrap();
        }
        for input in [Dies, Ask(Gpu, 'a'), WorkDone, WorkDone] {
            world = world.next(input).unwrap();
        }
        assert_eq!(route(&world), Some(Route::Vulkan), "{hangs:?}");
        assert_eq!(world.machine.reason(), Some(Reason::CudaBroke));
    }
}
