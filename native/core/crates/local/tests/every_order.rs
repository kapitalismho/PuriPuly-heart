use std::collections::{BTreeMap, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::Time;
use puripuly_local::desk::{
    Answer, DECODE_LIMIT_MS, Desk, Effect, Event, Heard, JobId, Note, Setup, Stage, TenantId,
    Trouble,
};
use puripuly_local::{Gpu, Model, Place, Route};

const EXPIRY_MS: u64 = 12_000;
const DRAIN: usize = 200;
const TRIAL: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Open(usize, bool),
    Submit(usize),
    Preview(usize),
    Withdraw(usize),
    Leave(usize),
    Off(usize, bool),
    Release(bool),
    Look,
    Fetched(bool),
    Works,
    Breaks,
    RunsOut,
    Exits,
    Wait(u64),
    ToNextWake,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Child {
    route: Route,
    model: Option<Model>,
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
    sitters: [Option<Sitter>; 3],
    opened: [u64; 3],
    holds: [Option<(u64, bool)>; 3],
    returning: bool,
    releasing: BTreeMap<u64, Model>,
    released: u64,
    looks: bool,
    excused: bool,
    broken: u8,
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
            sitters: [None, None, None],
            opened: [0; 3],
            holds: [None; 3],
            returning: false,
            releasing: BTreeMap::new(),
            released: 0,
            looks: false,
            excused: false,
            broken: 0,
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
                let before = world.holds[channel].replace((id, other));
                let setup = setup(world.place, other);
                let hold = Event::Hold {
                    by: id,
                    setup: setup.clone(),
                };
                world.apply(hold, None, false);
                if let Some((by, _)) = before {
                    let old = Event::LetGo {
                        by,
                        returning: false,
                    };
                    world.apply(old, None, false);
                }
                Event::Open { tenant: id, setup }
            }
            Input::Submit(channel) | Input::Preview(channel) => {
                let preview = matches!(input, Input::Preview(_));
                let now = world.now;
                let sitter = world.sitters[channel].as_mut()?;
                if sitter.asked == 2 {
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
                let (job, _) = sitter.jobs.pop_last()?;
                Event::Withdraw(job)
            }
            Input::Leave(channel) => Event::Leave(world.sitters[channel].take()?.id),
            Input::Off(channel, returning) => {
                if world.sitters[channel].is_some() {
                    return None;
                }
                let (by, _) = world.holds[channel].take()?;
                world.returning = returning;
                Event::LetGo { by, returning }
            }
            Input::Release(other) => {
                if world.released == 2 {
                    return None;
                }
                world.released += 1;
                let model = setup(world.place, other).model;
                world.releasing.insert(world.released, model);
                Event::Release {
                    number: world.released,
                    model,
                }
            }
            Input::Look => {
                world.looks |= world.desk.gpus().is_none() || world.child.is_none();
                Event::Look
            }
            Input::Fetched(ready) => {
                if !std::mem::take(&mut world.fetching) {
                    return None;
                }
                Event::Fetched(ready)
            }
            Input::Works | Input::Breaks | Input::RunsOut => {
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
                                took: Duration::ZERO,
                            })
                        } else if cancelled {
                            Err(Trouble::new("cancelled"))
                        } else if input == Input::RunsOut {
                            Err(Trouble::new("out_of_memory"))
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
        let idle = (self.child.as_ref()).is_some_and(|child| child.loaded && child.asks.is_empty());
        world.apply(event, answered, failed);
        world.looks &= !(self.is_looking() && !world.is_looking());
        let trail = &world.trail;
        let child = world.child.as_ref();
        let closing = child.is_some_and(|child| child.closing);
        let time = matches!(input, Input::Wait(_) | Input::ToNextWake);
        let outside = matches!(
            input,
            Input::Works | Input::Breaks | Input::RunsOut | Input::Exits | Input::Fetched(_)
        );
        if world.is_held() && !outside && (idle || !time) {
            assert_eq!(closing, stopped, "{trail:?}: a model in use was stopped");
            assert!(
                world.fetching || !self.fetching,
                "{trail:?}: a download in use was dropped"
            );
        }
        if matches!(input, Input::Off(0, false)) && world.is_left() && self.running().is_some() {
            assert!(
                child.is_none_or(|child| child.killed || stopped),
                "{trail:?}: a stop waits for the decode"
            );
        }
        let loaded = self.child.as_ref().is_some_and(|child| child.loaded);
        if input == Input::Off(0, true) && world.is_left() && world.place == Place::Cpu && loaded {
            assert_eq!(closing, stopped, "{trail:?}: a model was not kept");
        }
        if matches!(input, Input::Submit(_)) && previewing {
            assert!(
                child.is_some_and(|child| child.cancelled),
                "{trail:?}: a preview is in the way"
            );
        }
        if world.is_left() && !world.looks && (world.place == Place::Gpu || !world.returning) {
            assert!(
                (child.is_none() || closing) && !world.fetching,
                "{trail:?}: an unwanted model stays"
            );
        }
        Some(world)
    }

    fn is_looking(&self) -> bool {
        let child = self.child.as_ref().filter(|child| !child.closing);
        child.is_some_and(|child| child.asks.front() == Some(&Ask::Look))
    }

    fn is_left(&self) -> bool {
        self.sitters.iter().all(Option::is_none) && self.holds.iter().all(Option::is_none)
    }

    fn is_held(&self) -> bool {
        let held = |(_, other): &(u64, bool)| self.desk.setup() == Some(&setup(self.place, *other));
        self.holds.iter().flatten().any(held)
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
        for effect in self.desk.on_event(self.now, event) {
            match effect {
                Effect::Spawn(route) => {
                    assert!(self.child.is_none(), "{trail:?}: a second worker");
                    assert!(
                        self.is_held() || self.looks || self.sitters.iter().any(Option::is_some),
                        "{trail:?}: a start after the last stop"
                    );
                    self.child = Some(Child {
                        route,
                        model: None,
                        asks: VecDeque::new(),
                        loaded: false,
                        closing: false,
                        killed: false,
                        cancelled: false,
                    });
                }
                Effect::Look => self.ask(Ask::Look),
                Effect::Load(route, model) => {
                    assert_eq!(self.child.as_ref().map(|child| child.route), Some(route));
                    self.child.as_mut().expect("a worker").model = Some(model);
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
                    let sitter = self.sitter(tenant).expect("a tenant");
                    assert_eq!(sitter.seat, Seat::Waiting);
                    sitter.seat = Seat::Seated;
                    let other = sitter.other;
                    let wanted = setup(self.place, other).model;
                    let loaded = self.child.as_ref().and_then(|child| child.model);
                    assert_eq!(loaded, Some(wanted), "{trail:?}: another model is loaded");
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
                Effect::Released(number, gone) => {
                    let model = self.releasing.remove(&number).expect("one answer");
                    let child = self
                        .child
                        .as_ref()
                        .filter(|child| child.model == Some(model));
                    let of_model = |other: bool| setup(self.place, other).model == model;
                    let used = self.sitters.iter().flatten().any(|it| of_model(it.other))
                        || self
                            .holds
                            .iter()
                            .flatten()
                            .any(|(_, other)| of_model(*other));
                    let immortal = self.child.as_ref().is_some_and(|child| child.killed);
                    if gone {
                        assert!(child.is_none(), "{trail:?}: released while it is loaded");
                    } else {
                        assert!(used || immortal, "{trail:?}: nobody uses {model:?}");
                    }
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
                            self.broken = 0;
                        }
                    }
                }
                Effect::Note(Note::Restarting(trouble)) => {
                    let unread = self.place == Place::Cpu && &*trouble.code == "decode_failure";
                    let allowed = if unread { 2 } else { 1 };
                    assert!(self.broken < allowed, "{trail:?}: restarted too often");
                    let route = self.child.as_ref().map(|child| child.route);
                    assert!(
                        route == Some(Route::Cuda) || &*trouble.code != "out_of_memory",
                        "{trail:?}: started again without memory"
                    );
                    self.broken += 1;
                }
                Effect::Note(Note::Recovered | Note::GaveUp(_)) => self.broken = 0,
                Effect::Note(_) => {}
            }
        }
        self.excused = false;
        let serves = |sitter: &Sitter| self.desk.setup() == Some(&setup(self.place, sitter.other));
        if !self.is_held() && !self.sitters.iter().flatten().any(serves) {
            self.broken = 0;
        }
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

    fn settles(&self, gpus: &Arc<[Gpu]>, immortal: bool) {
        let mut world = self.clone();
        world.trail.push("-- drained".to_owned());
        for _ in 0..DRAIN {
            let closing = world
                .child
                .as_ref()
                .is_some_and(|child| child.closing && child.asks.is_empty() || child.killed);
            let order = if closing {
                [
                    if immortal {
                        Input::ToNextWake
                    } else {
                        Input::Exits
                    },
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
        assert!(
            world.releasing.is_empty(),
            "{:?}: never released",
            world.trail
        );
        for sitter in world.sitters.iter().flatten() {
            assert!(sitter.jobs.is_empty(), "{:?}: no answer", world.trail);
            assert_eq!(
                sitter.seat,
                Seat::Seated,
                "{:?}: never settled",
                world.trail
            );
        }
        if world.is_left() && !immortal {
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
        ..Gpu::default()
    }]
    .into();
    let mut known = HashSet::new();
    let mut waiting = VecDeque::from([(World::new(place), 0)]);
    while let Some((world, steps)) = waiting.pop_front() {
        world.settles(&gpus, false);
        world.settles(&gpus, true);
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
            Input::Leave(0),
            Input::Leave(1),
            Input::Off(0, false),
            Input::Off(1, true),
            Input::Works,
            Input::Breaks,
            Input::RunsOut,
            Input::Exits,
            Input::ToNextWake,
        ],
        false,
        11,
        120_000,
    );
}

#[test]
fn a_model_that_hangs_again_is_given_up_although_its_session_was_replaced() {
    let gpus: Arc<[Gpu]> = [].into();
    let mut world = World::new(Place::Gpu);
    for input in [
        Input::Open(0, false),
        Input::Works,
        Input::Works,
        Input::Submit(0),
        Input::Wait(EXPIRY_MS),
        Input::Leave(0),
        Input::Open(0, false),
        Input::ToNextWake,
    ] {
        world = world.next(input, &gpus).expect("a step");
    }
    assert_eq!(world.now, Time(1 + DECODE_LIMIT_MS));
    assert!(world.child.as_ref().is_some_and(|child| child.killed));
    world.opened[0] = 0;
    for input in [
        Input::Exits,
        Input::Works,
        Input::Submit(0),
        Input::Wait(EXPIRY_MS),
        Input::Leave(0),
        Input::Open(0, false),
    ] {
        world = world.next(input, &gpus).expect("a step");
    }
    assert!(world.desk.failure().is_none() && world.sitters[0].is_some());
    world = world.next(Input::ToNextWake, &gpus).expect("a step");
    let failure = world.desk.failure().map(|trouble| &*trouble.code);
    assert_eq!(failure, Some("local_decode_timeout"));
    assert!(world.sitters[0].is_none());
}

#[test]
fn unreadable_speech_ends_a_processor_model_at_the_third_sentence_and_a_card_at_the_second() {
    for (place, last) in [(Place::Cpu, 3), (Place::Gpu, 2)] {
        let gpus: Arc<[Gpu]> = [].into();
        let mut world = World::new(place);
        world = world.next(Input::Open(0, false), &gpus).expect("a step");
        for sentence in 1..=last {
            while !matches!(world.desk.stage(), Stage::Ready(_)) {
                let input = if world.child.as_ref().is_some_and(|child| child.closing) {
                    Input::Exits
                } else {
                    Input::Works
                };
                world = world.next(input, &gpus).expect("a step");
            }
            world.sitters[0].as_mut().expect("a sitter").asked = 0;
            for input in [Input::Submit(0), Input::Breaks] {
                world = world.next(input, &gpus).expect("a step");
            }
            assert_eq!(world.sitters[0].is_none(), sentence == last, "{place:?}");
        }
    }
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
            Input::Leave(0),
            Input::Leave(1),
            Input::Off(0, false),
            Input::Off(1, false),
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
            Input::Leave(0),
            Input::Leave(1),
            Input::Off(0, false),
            Input::Off(1, true),
            Input::Fetched(true),
            Input::Fetched(false),
            Input::Works,
            Input::Breaks,
            Input::RunsOut,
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
            Input::Leave(0),
            Input::Off(0, true),
            Input::Off(0, false),
            Input::Release(false),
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
fn a_trial_beside_a_channel_leaves_it_its_model() {
    for (place, other) in [
        (Place::Gpu, false),
        (Place::Gpu, true),
        (Place::Cpu, false),
        (Place::Cpu, true),
    ] {
        explore(
            place,
            &[
                Input::Open(0, false),
                Input::Open(TRIAL, other),
                Input::Submit(0),
                Input::Submit(TRIAL),
                Input::Leave(0),
                Input::Leave(TRIAL),
                Input::Off(0, false),
                Input::Off(TRIAL, true),
                Input::Works,
                Input::Exits,
                Input::ToNextWake,
            ],
            false,
            12,
            60_000,
        );
    }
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
            Input::Leave(1),
            Input::Works,
            Input::Breaks,
        ],
        false,
        12,
        120_000,
    );
}

#[test]
fn a_search_for_gpus_never_meets_a_start() {
    for cuda in [false, true] {
        explore(
            Place::Gpu,
            &[
                Input::Look,
                Input::Open(0, false),
                Input::Open(0, true),
                Input::Submit(0),
                Input::Leave(0),
                Input::Off(0, false),
                Input::Fetched(true),
                Input::Works,
                Input::Breaks,
                Input::Exits,
                Input::ToNextWake,
            ],
            cuda,
            12,
            120_000,
        );
    }
}

#[test]
fn a_deletion_is_answered_whatever_comes_next() {
    for place in [Place::Cpu, Place::Gpu] {
        explore(
            place,
            &[
                Input::Open(0, false),
                Input::Open(0, true),
                Input::Submit(0),
                Input::Leave(0),
                Input::Off(0, true),
                Input::Release(false),
                Input::Release(true),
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
}
