use std::collections::{BTreeMap, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use puripuly_base::Time;
use puripuly_local::desk::{
    Answer, DECODE_LIMIT_MS, Desk, Effect, Event, Heard, JobId, Note, Setup, TenantId, Trouble,
};
use puripuly_local::{Gpu, Model, Place, Route};

const EXPIRY_MS: u64 = 12_000;
const DRAIN: usize = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Open(usize, bool),
    Submit(usize),
    Preview(usize),
    Withdraw(usize),
    Leave(usize, bool),
    Unload,
    Fetched(bool),
    Works,
    Breaks,
    Exits,
    Wait(u64),
    ToNextWake,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Child {
    route: Route,
    asks: VecDeque<Ask>,
    loaded: bool,
    closing: bool,
    killed: bool,
    cancelled: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Ask {
    Look,
    Load,
    Decode(JobId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Seat {
    Waiting,
    Seated,
    Leaving,
}

#[derive(Clone, Debug, Hash)]
struct Sitter {
    id: TenantId,
    other: bool,
    seat: Seat,
    jobs: BTreeMap<JobId, bool>,
    asked: u64,
}

#[derive(Clone, Hash)]
struct World {
    now: Time,
    place: Place,
    desk: Desk,
    child: Option<Child>,
    fetching: bool,
    sitters: [Option<Sitter>; 2],
    opened: [u64; 2],
    excused: bool,
    broken: bool,
    trail: Vec<String>,
}

fn setup(place: Place, other: bool) -> Setup {
    let model = match (place, other) {
        (Place::Cpu, false) => Model::CohereNano,
        (Place::Cpu, true) => Model::Kanaria,
        (Place::Gpu, false) => Model::QwenGpu,
        (Place::Gpu, true) => Model::CohereGpu,
    };
    Setup {
        model,
        device: "auto".into(),
        words: [].into(),
    }
}

impl World {
    fn new(place: Place) -> Self {
        Self {
            now: Time(1),
            place,
            desk: Desk::new(place),
            child: None,
            fetching: false,
            sitters: [None, None],
            opened: [0, 0],
            excused: false,
            broken: false,
            trail: Vec::new(),
        }
    }

    fn key(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        let mut world = self.clone();
        world.trail.clear();
        world.hash(&mut hasher);
        hasher.finish()
    }

    fn next(&self, input: Input, gpus: &Arc<[Gpu]>) -> Option<Self> {
        let mut world = self.clone();
        world.trail.push(format!("{input:?}"));
        let mut answered = None;
        let event = match input {
            Input::Open(channel, other) => {
                if world.sitters[channel].is_some() || world.opened[channel] == 2 {
                    return None;
                }
                world.opened[channel] += 1;
                let id = channel as u64 * 10 + world.opened[channel];
                world.sitters[channel] = Some(Sitter {
                    id,
                    other,
                    seat: Seat::Waiting,
                    jobs: BTreeMap::new(),
                    asked: 0,
                });
                Event::Open {
                    tenant: id,
                    setup: setup(world.place, other),
                }
            }
            Input::Submit(channel) | Input::Preview(channel) => {
                let preview = matches!(input, Input::Preview(_));
                let now = world.now;
                let sitter = world.sitters[channel].as_mut()?;
                if sitter.seat == Seat::Leaving || sitter.asked == 2 {
                    return None;
                }
                let job = JobId {
                    tenant: sitter.id,
                    number: sitter.asked,
                };
                sitter.asked += 1;
                sitter.jobs.insert(job, preview);
                Event::Submit {
                    job,
                    expires: now.after(EXPIRY_MS),
                    preview,
                }
            }
            Input::Withdraw(channel) => {
                let sitter = world.sitters[channel].as_mut()?;
                if sitter.seat == Seat::Leaving {
                    return None;
                }
                let (job, _) = sitter.jobs.pop_last()?;
                Event::Withdraw(job)
            }
            Input::Leave(channel, at_once) => {
                let sitter = world.sitters[channel].as_mut()?;
                if sitter.seat == Seat::Leaving || (!at_once && !sitter.jobs.is_empty()) {
                    return None;
                }
                sitter.seat = Seat::Leaving;
                sitter.jobs.clear();
                Event::Leave {
                    tenant: sitter.id,
                    at_once,
                }
            }
            Input::Unload => Event::Unload,
            Input::Fetched(ready) => {
                if !std::mem::take(&mut world.fetching) {
                    return None;
                }
                Event::Fetched(ready)
            }
            Input::Works | Input::Breaks => {
                let works = input == Input::Works;
                let child = world.child.as_mut()?;
                if child.killed {
                    return None;
                }
                let ask = child.asks.pop_front()?;
                let cancelled = std::mem::take(&mut child.cancelled);
                match ask {
                    Ask::Look if works => Event::Found(gpus.clone()),
                    Ask::Load if works => {
                        child.loaded = true;
                        Event::Loaded
                    }
                    Ask::Decode(job) => {
                        answered = Some(job);
                        Event::Answered(if works {
                            Ok(Heard {
                                text: "text".into(),
                                language: None,
                            })
                        } else if cancelled {
                            Err(Trouble::new("cancelled"))
                        } else {
                            Err(Trouble::new("decode_failure"))
                        })
                    }
                    _ => Event::Refused(Trouble::new("model_invalid")),
                }
            }
            Input::Exits => {
                world.child.take()?;
                world.excused = true;
                Event::Exited(Trouble::new("worker_process_exited"))
            }
            Input::Wait(milliseconds) => {
                world.now = world.now.after(milliseconds);
                Event::Tick
            }
            Input::ToNextWake => {
                let wake = world.desk.next_wake()?;
                assert!(wake > world.now, "{:?} would spin", world.trail);
                world.now = wake;
                Event::Tick
            }
        };
        let failed = matches!(
            &event,
            Event::Refused(_) | Event::Exited(_) | Event::Answered(Err(_))
        );
        let previewing = world.running().is_some_and(|job| {
            let sitter = world
                .sitters
                .iter()
                .flatten()
                .find(|sitter| sitter.id == job.tenant);
            sitter.is_some_and(|sitter| sitter.jobs.get(&job) == Some(&true))
        });
        let stopped = world.child.as_ref().is_some_and(|child| child.closing);
        world.apply(event, answered, failed);
        let trail = &world.trail;
        let child = world.child.as_ref();
        let closing = child.is_some_and(|child| child.closing);
        let seated = |sitter: &&Sitter| sitter.seat == Seat::Seated;
        if matches!(input, Input::Leave(..))
            && world.sitters.iter().flatten().any(|sitter| seated(&sitter))
        {
            assert!(
                closing == stopped,
                "{trail:?}: the other channel lost its worker"
            );
        }
        if matches!(input, Input::Submit(_)) && previewing {
            assert!(
                child.is_some_and(|child| child.cancelled),
                "{trail:?}: a preview is in the way"
            );
        }
        if world.sitters.iter().all(Option::is_none)
            && (world.place == Place::Gpu || input == Input::Unload)
        {
            assert!(
                child.is_none() || closing,
                "{trail:?}: an unwanted model stays"
            );
        }
        Some(world)
    }

    fn running(&self) -> Option<JobId> {
        match self.child.as_ref()?.asks.front()? {
            Ask::Decode(job) => Some(*job),
            _ => None,
        }
    }

    fn sitter(&mut self, tenant: TenantId) -> Option<&mut Sitter> {
        self.sitters
            .iter_mut()
            .flatten()
            .find(|sitter| sitter.id == tenant)
    }

    fn apply(&mut self, event: Event, answered: Option<JobId>, failed: bool) {
        let late = |world: &Self, job: JobId| {
            answered == Some(job) || failed || world.excused || world.child.is_none()
        };
        let trail = self.trail.clone();
        let mut gone = Vec::new();
        for effect in self.desk.on_event(self.now, event) {
            match effect {
                Effect::Spawn(route) => {
                    assert!(self.child.is_none(), "{trail:?}: a second worker");
                    assert!(
                        self.sitters
                            .iter()
                            .flatten()
                            .any(|sitter| sitter.seat != Seat::Leaving),
                        "{trail:?}: a start after the last stop"
                    );
                    self.child = Some(Child {
                        route,
                        asks: VecDeque::new(),
                        loaded: false,
                        closing: false,
                        killed: false,
                        cancelled: false,
                    });
                }
                Effect::Look => self.ask(Ask::Look),
                Effect::Load(route) => {
                    assert_eq!(self.child.as_ref().map(|child| child.route), Some(route));
                    self.ask(Ask::Load);
                }
                Effect::Fetch => {
                    assert!(self.child.is_none() && !self.fetching, "{trail:?}");
                    self.fetching = true;
                }
                Effect::DropFetch => {
                    assert!(std::mem::take(&mut self.fetching), "{trail:?}");
                }
                Effect::Decode(job) => {
                    let child = self.child.as_ref().expect("a worker");
                    assert!(child.loaded && child.asks.is_empty(), "{trail:?}");
                    let known = self.sitter(job.tenant).is_some_and(|sitter| {
                        sitter.seat == Seat::Seated && sitter.jobs.contains_key(&job)
                    });
                    assert!(known, "{trail:?}: {job:?} is not to be decoded here");
                    self.ask(Ask::Decode(job));
                }
                Effect::Cancel(job) => {
                    let known = self
                        .sitter(job.tenant)
                        .and_then(|sitter| sitter.jobs.get(&job).copied());
                    assert!(
                        known.is_none_or(|preview| preview),
                        "{trail:?}: the work of another channel was cancelled"
                    );
                    self.child.as_mut().expect("a worker").cancelled = true;
                }
                Effect::Close | Effect::Kill => {
                    let kill = effect == Effect::Kill;
                    let running = self
                        .child
                        .as_ref()
                        .and_then(|child| match child.asks.front() {
                            Some(Ask::Decode(job)) => Some(*job),
                            _ => None,
                        });
                    if let Some(job) = running {
                        let wanted = self
                            .sitter(job.tenant)
                            .is_some_and(|sitter| sitter.jobs.contains_key(&job));
                        assert!(!wanted, "{trail:?}: a wanted decode was stopped");
                    }
                    let child = self.child.as_mut().expect("a worker");
                    child.closing = true;
                    child.killed |= kill;
                }
                Effect::Opened(tenant) => {
                    if self
                        .sitters
                        .iter()
                        .flatten()
                        .all(|sitter| sitter.seat != Seat::Seated)
                    {
                        self.broken = false;
                    }
                    let sitter = self.sitter(tenant).expect("a tenant");
                    assert_eq!(sitter.seat, Seat::Waiting);
                    sitter.seat = Seat::Seated;
                    let others: HashSet<_> = self
                        .sitters
                        .iter()
                        .flatten()
                        .filter(|sitter| sitter.seat == Seat::Seated)
                        .map(|sitter| sitter.other)
                        .collect();
                    assert_eq!(others.len(), 1, "{trail:?}: two models at once");
                }
                Effect::Refused(tenant, _) => self.ended(tenant, Seat::Waiting),
                Effect::Evicted(tenant, _) => self.ended(tenant, Seat::Seated),
                Effect::Gone(tenant) => {
                    gone.push(tenant);
                    self.ended(tenant, Seat::Leaving);
                }
                Effect::Answer(job, answer) => {
                    let now = self.now;
                    let known = self
                        .sitter(job.tenant)
                        .and_then(|sitter| sitter.jobs.remove(&job));
                    let preview = known.unwrap_or_else(|| {
                        panic!("{trail:?}: {job:?} answered twice or for nobody")
                    });
                    match answer {
                        Answer::Skipped => assert!(preview, "{trail:?}: sound was dropped"),
                        Answer::Failed { decode_ms, .. } => {
                            assert!(late(self, job) || decode_ms >= DECODE_LIMIT_MS, "{trail:?}")
                        }
                        Answer::Expired => assert!(now.0 >= EXPIRY_MS, "{trail:?}"),
                        Answer::Heard { .. } => {
                            assert_eq!(answered, Some(job));
                            self.broken = false;
                        }
                    }
                }
                Effect::Note(Note::Restarting(_)) => {
                    assert!(!self.broken, "{trail:?}: restarted twice");
                    self.broken = true;
                }
                Effect::Note(Note::Recovered) => self.broken = false,
                Effect::Note(_) => {}
            }
        }
        let working = self.child.as_ref().filter(|child| !child.killed);
        if let Some(Ask::Decode(job)) = working.and_then(|child| child.asks.front()) {
            assert!(!gone.contains(&job.tenant), "{trail:?}: {job:?} still runs");
        }
        self.excused = false;
        if let Some(wake) = self.desk.next_wake() {
            assert!(wake > self.now, "{trail:?} would spin");
        }
    }

    fn ask(&mut self, ask: Ask) {
        let child = self.child.as_mut().expect("a worker");
        assert!(!child.closing, "{:?}: {ask:?} after the stop", self.trail);
        child.asks.push_back(ask);
    }

    fn ended(&mut self, tenant: TenantId, seat: Seat) {
        let place = self
            .sitters
            .iter()
            .position(|sitter| sitter.as_ref().is_some_and(|sitter| sitter.id == tenant));
        let sitter = self.sitters[place.expect("a tenant")].take();
        assert_eq!(
            sitter.map(|sitter| sitter.seat),
            Some(seat),
            "{:?}",
            self.trail
        );
    }

    fn settles(&self, gpus: &Arc<[Gpu]>) {
        let mut world = self.clone();
        world.trail.push("-- drained".to_owned());
        for _ in 0..DRAIN {
            let closing = world
                .child
                .as_ref()
                .is_some_and(|child| child.closing && child.asks.is_empty() || child.killed);
            let order = if closing {
                [
                    Input::Exits,
                    Input::Works,
                    Input::Fetched(true),
                    Input::ToNextWake,
                ]
            } else {
                [
                    Input::Works,
                    Input::Fetched(true),
                    Input::ToNextWake,
                    Input::Exits,
                ]
            };
            let idle = world
                .child
                .as_ref()
                .is_none_or(|child| child.asks.is_empty());
            let next = order
                .into_iter()
                .filter(|input| *input != Input::Exits || closing || !idle)
                .find_map(|input| world.next(input, gpus));
            match next {
                Some(next) => world = next,
                None => break,
            }
        }
        for sitter in world.sitters.iter().flatten() {
            assert!(sitter.jobs.is_empty(), "{:?}: no answer", world.trail);
            assert_eq!(
                sitter.seat,
                Seat::Seated,
                "{:?}: never settled",
                world.trail
            );
        }
        if world.sitters.iter().all(Option::is_none) {
            assert!(world.child.is_none(), "{:?}: a worker stays", world.trail);
            assert!(!world.fetching, "{:?}: the download goes on", world.trail);
        }
    }
}

fn explore(place: Place, inputs: &[Input], cuda: bool, depth: usize, limit: usize) {
    let gpus: Arc<[Gpu]> = [Gpu {
        id: "gpu:0".into(),
        name: "GPU 0".into(),
        description: "NVIDIA GeForce RTX 4070".into(),
        runs_cuda: cuda,
    }]
    .into();
    let mut known = HashSet::new();
    let mut waiting = VecDeque::from([(World::new(place), 0)]);
    while let Some((world, steps)) = waiting.pop_front() {
        world.settles(&gpus);
        if steps == depth {
            continue;
        }
        for input in inputs {
            if let Some(next) = world.next(*input, &gpus)
                && known.len() < limit
                && known.insert(next.key())
            {
                waiting.push_back((next, steps + 1));
            }
        }
    }
    println!("{} states", known.len());
    assert!(known.len() > 1_000);
}

#[test]
fn two_channels_share_one_worker_in_every_order() {
    explore(
        Place::Gpu,
        &[
            Input::Open(0, false),
            Input::Open(1, false),
            Input::Submit(0),
            Input::Submit(1),
            Input::Leave(0, true),
            Input::Leave(1, true),
            Input::Works,
            Input::Breaks,
            Input::Exits,
            Input::ToNextWake,
        ],
        false,
        11,
        120_000,
    );
}

#[test]
fn a_changed_model_waits_for_the_other_channel() {
    explore(
        Place::Gpu,
        &[
            Input::Open(0, false),
            Input::Open(1, true),
            Input::Submit(0),
            Input::Submit(1),
            Input::Leave(0, true),
            Input::Leave(0, false),
            Input::Works,
            Input::Exits,
            Input::Wait(5_000),
            Input::ToNextWake,
        ],
        false,
        11,
        120_000,
    );
}

#[test]
fn cuda_gives_way_to_vulkan_in_every_order() {
    explore(
        Place::Gpu,
        &[
            Input::Open(0, false),
            Input::Open(1, false),
            Input::Submit(0),
            Input::Leave(0, true),
            Input::Leave(1, true),
            Input::Fetched(true),
            Input::Fetched(false),
            Input::Works,
            Input::Breaks,
            Input::Exits,
            Input::ToNextWake,
        ],
        true,
        12,
        120_000,
    );
}

#[test]
fn a_processor_model_is_kept_only_while_it_may_return() {
    explore(
        Place::Cpu,
        &[
            Input::Open(0, false),
            Input::Open(0, true),
            Input::Submit(0),
            Input::Preview(0),
            Input::Withdraw(0),
            Input::Leave(0, true),
            Input::Leave(0, false),
            Input::Unload,
            Input::Works,
            Input::Breaks,
            Input::Exits,
            Input::ToNextWake,
        ],
        false,
        13,
        120_000,
    );
}

#[test]
fn previews_never_hold_up_real_work() {
    explore(
        Place::Gpu,
        &[
            Input::Open(0, false),
            Input::Open(1, false),
            Input::Preview(0),
            Input::Preview(1),
            Input::Submit(0),
            Input::Submit(1),
            Input::Withdraw(0),
            Input::Leave(1, true),
            Input::Works,
            Input::Breaks,
        ],
        false,
        12,
        120_000,
    );
}
