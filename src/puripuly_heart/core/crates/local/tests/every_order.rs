use std::collections::{BTreeMap, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write;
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
}

#[derive(Default)]
struct Trail {
    steps: Vec<(Option<usize>, Input)>,
    from: Option<usize>,
    then: Vec<Input>,
    draining: bool,
}

impl Trail {
    fn step(&mut self, world: &mut World, input: Input, gpus: &Arc<[Gpu]>) -> bool {
        self.then.push(input);
        let stepped = world.step(input, gpus).is_some();
        if !stepped {
            self.then.pop();
        }
        stepped
    }
}

impl Drop for Trail {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        let mut path = Vec::new();
        let mut at = self.from;
        while let Some(step) = at {
            let (before, input) = self.steps[step];
            path.push(input);
            at = before;
        }
        path.reverse();
        if self.draining {
            eprintln!("after {path:?}, drained by {:?}", self.then);
        } else {
            path.extend(&self.then);
            eprintln!("after {path:?}");
        }
    }
}

fn model(place: Place, other: bool) -> Model {
    match (place, other) {
        (Place::Cpu, false) => Model::CohereNano,
        (Place::Cpu, true) => Model::Kanaria,
        (Place::Gpu, false) => Model::QwenGpu,
        (Place::Gpu, true) => Model::CohereGpu,
    }
}

fn setup(place: Place, other: bool) -> Setup {
    Setup {
        model: model(place, other),
        device: "auto".into(),
        words: [].into(),
    }
}

fn is_setup(setup: &Setup, place: Place, other: bool) -> bool {
    let Setup {
        model: chosen,
        device,
        words,
    } = setup;
    *chosen == model(place, other) && &**device == "auto" && words.is_empty()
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
        }
    }

    fn key(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.hash(&mut hasher);
        hasher.finish()
    }

    fn step(&mut self, input: Input, gpus: &Arc<[Gpu]>) -> Option<()> {
        let was_fetching = self.fetching;
        let was_looking = self.is_looking();
        let was_running = self.running().is_some();
        let was_loaded = self.child.as_ref().is_some_and(|child| child.loaded);
        let was_idle = was_loaded
            && self
                .child
                .as_ref()
                .is_some_and(|child| child.asks.is_empty());
        let mut answered = None;
        let event = match input {
            Input::Open(channel, other) => {
                if self.sitters[channel].is_some() || self.opened[channel] == 2 {
                    return None;
                }
                self.opened[channel] += 1;
                let id = channel as u64 * 10 + self.opened[channel];
                self.sitters[channel] = Some(Sitter {
                    id,
                    other,
                    seat: Seat::Waiting,
                    jobs: BTreeMap::new(),
                    asked: 0,
                });
                let before = self.holds[channel].replace((id, other));
                let setup = setup(self.place, other);
                let hold = Event::Hold {
                    by: id,
                    setup: setup.clone(),
                };
                self.apply(hold, None, false);
                if let Some((by, _)) = before {
                    let old = Event::LetGo {
                        by,
                        returning: false,
                    };
                    self.apply(old, None, false);
                }
                Event::Open { tenant: id, setup }
            }
            Input::Submit(channel) | Input::Preview(channel) => {
                let preview = matches!(input, Input::Preview(_));
                let now = self.now;
                let sitter = self.sitters[channel].as_mut()?;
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
                let sitter = self.sitters[channel].as_mut()?;
                let (job, _) = sitter.jobs.pop_last()?;
                Event::Withdraw(job)
            }
            Input::Leave(channel) => Event::Leave(self.sitters[channel].take()?.id),
            Input::Off(channel, returning) => {
                if self.sitters[channel].is_some() {
                    return None;
                }
                let (by, _) = self.holds[channel].take()?;
                self.returning = returning;
                Event::LetGo { by, returning }
            }
            Input::Release(other) => {
                if self.released == 2 {
                    return None;
                }
                self.released += 1;
                let model = model(self.place, other);
                self.releasing.insert(self.released, model);
                Event::Release {
                    number: self.released,
                    model,
                }
            }
            Input::Look => {
                self.looks |= self.desk.gpus().is_none() || self.child.is_none();
                Event::Look
            }
            Input::Fetched(ready) => {
                if !std::mem::take(&mut self.fetching) {
                    return None;
                }
                Event::Fetched(ready)
            }
            Input::Works | Input::Breaks | Input::RunsOut => {
                let works = input == Input::Works;
                let child = self.child.as_mut()?;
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
                self.child.take()?;
                self.excused = true;
                Event::Exited(Trouble::new("worker_process_exited"))
            }
            Input::Wait(milliseconds) => {
                self.now = self.now.after(milliseconds);
                Event::Tick
            }
            Input::ToNextWake => {
                let wake = self.desk.next_wake()?;
                assert!(wake > self.now, "would spin");
                self.now = wake;
                Event::Tick
            }
        };
        let failed = matches!(
            &event,
            Event::Refused(_) | Event::Exited(_) | Event::Answered(Err(_))
        );
        let previewing = self.running().is_some_and(|job| {
            let sitter = self
                .sitters
                .iter()
                .flatten()
                .find(|sitter| sitter.id == job.tenant);
            sitter.is_some_and(|sitter| sitter.jobs.get(&job) == Some(&true))
        });
        let stopped = self.child.as_ref().is_some_and(|child| child.closing);
        self.apply(event, answered, failed);
        self.looks &= !(was_looking && !self.is_looking());
        let child = self.child.as_ref();
        let closing = child.is_some_and(|child| child.closing);
        let time = matches!(input, Input::Wait(_) | Input::ToNextWake);
        let outside = matches!(
            input,
            Input::Works | Input::Breaks | Input::RunsOut | Input::Exits | Input::Fetched(_)
        );
        if !outside && (was_idle || !time) && self.is_held() {
            assert_eq!(closing, stopped, "a model in use was stopped");
            assert!(
                self.fetching || !was_fetching,
                "a download in use was dropped"
            );
        }
        if matches!(input, Input::Off(0, false)) && self.is_left() && was_running {
            assert!(
                child.is_none_or(|child| child.killed || stopped),
                "a stop waits for the decode"
            );
        }
        if input == Input::Off(0, true) && self.is_left() && self.place == Place::Cpu && was_loaded
        {
            assert_eq!(closing, stopped, "a model was not kept");
        }
        if matches!(input, Input::Submit(_)) && previewing {
            assert!(
                child.is_some_and(|child| child.cancelled),
                "a preview is in the way"
            );
        }
        if self.is_left() && !self.looks && (self.place == Place::Gpu || !self.returning) {
            assert!(
                (child.is_none() || closing) && !self.fetching,
                "an unwanted model stays"
            );
        }
        Some(())
    }

    fn is_looking(&self) -> bool {
        let child = self.child.as_ref().filter(|child| !child.closing);
        child.is_some_and(|child| child.asks.front() == Some(&Ask::Look))
    }

    fn is_left(&self) -> bool {
        self.sitters.iter().all(Option::is_none) && self.holds.iter().all(Option::is_none)
    }

    fn is_held(&self) -> bool {
        self.desk.setup().is_some_and(|setup| {
            let mut holds = self.holds.iter().flatten();
            holds.any(|(_, other)| is_setup(setup, self.place, *other))
        })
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
        for effect in self.desk.on_event(self.now, event) {
            match effect {
                Effect::Spawn(route) => {
                    assert!(self.child.is_none(), "a second worker");
                    assert!(
                        self.is_held() || self.looks || self.sitters.iter().any(Option::is_some),
                        "a start after the last stop"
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
                    assert!(self.child.is_none() && !self.fetching);
                    self.fetching = true;
                }
                Effect::DropFetch => {
                    assert!(std::mem::take(&mut self.fetching));
                }
                Effect::Decode(job) => {
                    let child = self.child.as_ref().expect("a worker");
                    assert!(child.loaded && child.asks.is_empty());
                    let known = self.sitter(job.tenant).is_some_and(|sitter| {
                        sitter.seat == Seat::Seated && sitter.jobs.contains_key(&job)
                    });
                    assert!(known, "{job:?} is not to be decoded here");
                    self.ask(Ask::Decode(job));
                }
                Effect::Cancel(job) => {
                    let known = self
                        .sitter(job.tenant)
                        .and_then(|sitter| sitter.jobs.get(&job).copied());
                    assert!(
                        known.is_none_or(|preview| preview),
                        "the work of another channel was cancelled"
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
                        assert!(!wanted, "a wanted decode was stopped");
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
                    let wanted = model(self.place, other);
                    let loaded = self.child.as_ref().and_then(|child| child.model);
                    assert_eq!(loaded, Some(wanted), "another model is loaded");
                    let others: HashSet<_> = self
                        .sitters
                        .iter()
                        .flatten()
                        .filter(|sitter| sitter.seat == Seat::Seated)
                        .map(|sitter| sitter.other)
                        .collect();
                    assert_eq!(others.len(), 1, "two models at once");
                }
                Effect::Refused(tenant, _) => self.ended(tenant, Seat::Waiting),
                Effect::Evicted(tenant, _) => self.ended(tenant, Seat::Seated),
                Effect::Released(number, gone) => {
                    let released = self.releasing.remove(&number).expect("one answer");
                    let child = self
                        .child
                        .as_ref()
                        .filter(|child| child.model == Some(released));
                    let of_model = |other: bool| model(self.place, other) == released;
                    let used = self.sitters.iter().flatten().any(|it| of_model(it.other))
                        || self
                            .holds
                            .iter()
                            .flatten()
                            .any(|(_, other)| of_model(*other));
                    let immortal = self.child.as_ref().is_some_and(|child| child.killed);
                    if gone {
                        assert!(child.is_none(), "released while it is loaded");
                    } else {
                        assert!(used || immortal, "nobody uses {released:?}");
                    }
                }
                Effect::Answer(job, answer) => {
                    let now = self.now;
                    let known = self
                        .sitter(job.tenant)
                        .and_then(|sitter| sitter.jobs.remove(&job));
                    let preview =
                        known.unwrap_or_else(|| panic!("{job:?} answered twice or for nobody"));
                    match answer {
                        Answer::Skipped => assert!(preview, "sound was dropped"),
                        Answer::Failed { decode_ms, .. } => {
                            assert!(late(self, job) || decode_ms >= DECODE_LIMIT_MS)
                        }
                        Answer::Expired => assert!(now.0 >= EXPIRY_MS),
                        Answer::Heard { .. } => {
                            assert_eq!(answered, Some(job));
                            self.broken = 0;
                        }
                    }
                }
                Effect::Note(Note::Restarting(trouble)) => {
                    let unread = self.place == Place::Cpu && &*trouble.code == "decode_failure";
                    let allowed = if unread { 2 } else { 1 };
                    assert!(self.broken < allowed, "restarted too often");
                    let route = self.child.as_ref().map(|child| child.route);
                    assert!(
                        route == Some(Route::Cuda) || &*trouble.code != "out_of_memory",
                        "started again without memory"
                    );
                    self.broken += 1;
                }
                Effect::Note(Note::Recovered | Note::GaveUp(_)) => self.broken = 0,
                Effect::Note(_) => {}
            }
        }
        self.excused = false;
        let serves = |sitter: &Sitter| {
            let setup = self.desk.setup();
            setup.is_some_and(|setup| is_setup(setup, self.place, sitter.other))
        };
        if !self.is_held() && !self.sitters.iter().flatten().any(serves) {
            self.broken = 0;
        }
        if let Some(wake) = self.desk.next_wake() {
            assert!(wake > self.now, "would spin");
        }
    }

    fn ask(&mut self, ask: Ask) {
        let child = self.child.as_mut().expect("a worker");
        assert!(!child.closing, "{ask:?} after the stop");
        child.asks.push_back(ask);
    }

    fn ended(&mut self, tenant: TenantId, seat: Seat) {
        let place = self
            .sitters
            .iter()
            .position(|sitter| sitter.as_ref().is_some_and(|sitter| sitter.id == tenant));
        let sitter = self.sitters[place.expect("a tenant")].take();
        assert_eq!(sitter.map(|sitter| sitter.seat), Some(seat));
    }

    fn settles(mut self, gpus: &Arc<[Gpu]>, immortal: bool, trail: &mut Trail) -> bool {
        trail.then.clear();
        trail.draining = true;
        let mut closed = false;
        for _ in 0..DRAIN {
            let closing = self
                .child
                .as_ref()
                .is_some_and(|child| child.closing && child.asks.is_empty() || child.killed);
            closed |= closing;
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
            let idle = self
                .child
                .as_ref()
                .is_none_or(|child| child.asks.is_empty());
            let stepped = order
                .into_iter()
                .filter(|input| *input != Input::Exits || closing || !idle)
                .any(|input| trail.step(&mut self, input, gpus));
            if !stepped {
                break;
            }
        }
        assert!(self.releasing.is_empty(), "never released");
        for sitter in self.sitters.iter().flatten() {
            assert!(sitter.jobs.is_empty(), "no answer");
            assert_eq!(sitter.seat, Seat::Seated, "never settled");
        }
        if self.is_left() && !immortal {
            assert!(self.child.is_none(), "a worker stays");
            assert!(!self.fetching, "the download goes on");
        }
        trail.then.clear();
        trail.draining = false;
        closed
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
    let mut waiting = VecDeque::from([(World::new(place), 0, None)]);
    let mut trail = Trail::default();
    let mut left_out = None;
    while let Some((world, steps, at)) = waiting.pop_front() {
        trail.from = at;
        let closed = world.clone().settles(&gpus, false, &mut trail);
        if closed {
            world.clone().settles(&gpus, true, &mut trail);
        }
        if steps == depth {
            continue;
        }
        let mut unused = None;
        for input in inputs {
            let mut next = unused.take().unwrap_or_else(|| world.clone());
            if !trail.step(&mut next, *input, &gpus) {
                unused = Some(next);
                continue;
            }
            trail.then.clear();
            if known.len() < limit {
                if known.insert(next.key()) {
                    waiting.push_back((next, steps + 1, Some(trail.steps.len())));
                    trail.steps.push((at, *input));
                }
            } else if left_out.is_none() && !known.contains(&next.key()) {
                left_out = Some(steps);
            }
        }
    }
    drop(trail);
    println!("{} states", known.len());
    if let Some(steps) = left_out {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("explore");
        writeln!(
            std::io::stderr(),
            "{name}: new states were left out at the limit of {limit}: \
             every order was tried only up to {steps} of {depth} steps"
        )
        .expect("a report");
    }
    assert!(known.len() > 1_000);
}

#[test]
fn incomplete_output_does_not_cost_a_worker_or_a_repair() {
    let mut desk = Desk::new(Place::Gpu);
    let mut send = |event| desk.on_event(Time(1), event);
    let open = || Event::Open {
        tenant: 1,
        setup: setup(Place::Gpu, false),
    };
    let submit = |number| Event::Submit {
        job: JobId { tenant: 1, number },
        expires: Time(EXPIRY_MS),
        preview: false,
    };
    let gone = || Event::Exited(Trouble::new("worker_closed"));
    send(Event::Found(
        [Gpu {
            id: "gpu:0".into(),
            description: "NVIDIA GeForce RTX 4070".into(),
            runs_cuda: true,
            ..Gpu::default()
        }]
        .into(),
    ));
    send(open());
    send(Event::Fetched(true));
    send(Event::Loaded);
    send(submit(1));
    for (number, reason, status) in [(1, "output_repetition", 19), (2, "output_truncated", 18)] {
        send(submit(number + 1));
        let mut error = Trouble::new("decode_failure");
        error.native = Some((reason.into(), status));
        let effects = send(Event::Answered(Err(error.clone())));
        assert!(matches!(
            effects.as_slice(),
            [
                Effect::Answer(job, Answer::Failed { trouble, .. }),
                Effect::Note(Note::Incomplete(_)),
                Effect::Decode(next)
            ] if job.number == number && trouble == &error && next.number == number + 1
        ));
    }
    for code in ["backend_failure", "out_of_memory", "decode_failure"] {
        let mut broken = desk.clone();
        let error = Event::Answered(Err(Trouble::new(code)));
        assert!(broken.on_event(Time(2), error).contains(&Effect::Close));
        assert!(
            broken
                .on_event(Time(3), gone())
                .contains(&Effect::Load(Route::Vulkan, Model::QwenGpu))
        );
    }
    let mut send = |event| desk.on_event(Time(4), event);
    send(Event::Leave(1));
    send(gone());
    send(open());
    assert!(send(Event::Fetched(true)).contains(&Effect::Load(Route::Cuda, Model::QwenGpu)));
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
    let mut trail = Trail::default();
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
        assert!(trail.step(&mut world, input, &gpus), "no step: {input:?}");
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
        assert!(trail.step(&mut world, input, &gpus), "no step: {input:?}");
    }
    assert!(world.desk.failure().is_none() && world.sitters[0].is_some());
    assert!(trail.step(&mut world, Input::ToNextWake, &gpus), "no wake");
    let failure = world.desk.failure().map(|trouble| &*trouble.code);
    assert_eq!(failure, Some("local_decode_timeout"));
    assert!(world.sitters[0].is_none());
}

#[test]
fn unreadable_speech_ends_a_processor_model_at_the_third_sentence_and_a_card_at_the_second() {
    for (place, last) in [(Place::Cpu, 3), (Place::Gpu, 2)] {
        let gpus: Arc<[Gpu]> = [].into();
        let mut world = World::new(place);
        let mut trail = Trail::default();
        assert!(trail.step(&mut world, Input::Open(0, false), &gpus));
        for sentence in 1..=last {
            while !matches!(world.desk.stage(), Stage::Ready(_)) {
                let input = if world.child.as_ref().is_some_and(|child| child.closing) {
                    Input::Exits
                } else {
                    Input::Works
                };
                assert!(trail.step(&mut world, input, &gpus), "no step: {input:?}");
            }
            world.sitters[0].as_mut().expect("a sitter").asked = 0;
            for input in [Input::Submit(0), Input::Breaks] {
                assert!(trail.step(&mut world, input, &gpus), "no step: {input:?}");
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
