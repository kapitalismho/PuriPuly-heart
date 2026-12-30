use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::Time;

use crate::catalog::{Model, Place};
use crate::gpu::{self, Gpu};

pub const LOOK_LIMIT_MS: u64 = 60_000;
pub const LOAD_LIMIT_MS: u64 = 300_000;
pub const KANARIA_LOAD_LIMIT_MS: u64 = 60_000;
pub const FETCH_LIMIT_MS: u64 = 1_800_000;
pub const DECODE_LIMIT_MS: u64 = 30_000;
pub const SWITCH_LIMIT_MS: u64 = 45_000;
pub const KEEP_MS: u64 = 600_000;
pub const GRACE_MS: u64 = 2_000;
pub const KILL_LIMIT_MS: u64 = 5_000;
pub const NOT_LAUNCHED: &str = "worker_launch_failed";

pub type TenantId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JobId {
    pub tenant: TenantId,
    pub number: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Setup {
    pub model: Model,
    pub device: Arc<str>,
    pub words: Arc<[Arc<str>]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Route {
    Cpu,
    Vulkan,
    Cuda,
}

impl Route {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
            Self::Cuda => "cuda",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Trouble {
    pub code: Arc<str>,
    pub native: Option<(Arc<str>, i32)>,
    pub exit: Option<i32>,
}

impl Trouble {
    pub fn new(code: &str) -> Self {
        Self {
            code: code.into(),
            native: None,
            exit: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Heard {
    pub text: Arc<str>,
    pub language: Option<Arc<str>>,
    pub took: Duration,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Open {
        tenant: TenantId,
        setup: Setup,
    },
    OpenAtOnce {
        tenant: TenantId,
        setup: Setup,
    },
    Submit {
        job: JobId,
        expires: Time,
        preview: bool,
    },
    Withdraw(JobId),
    Leave(TenantId),
    Hold {
        by: u64,
        setup: Setup,
    },
    LetGo {
        by: u64,
        returning: bool,
    },
    Release {
        number: u64,
        model: Model,
    },
    Look,
    Found(Arc<[Gpu]>),
    Fetched(bool),
    Loaded,
    Refused(Trouble),
    Answered(Result<Heard, Trouble>),
    Exited(Trouble),
    Tick,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    Spawn(Route),
    Look,
    Fetch,
    DropFetch,
    Load(Route, Model),
    Decode(JobId),
    Cancel(JobId),
    Close,
    Kill,
    Opened(TenantId),
    Refused(TenantId, Trouble),
    Evicted(TenantId, Trouble),
    Released(u64, bool),
    Answer(JobId, Answer),
    Note(Note),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Heard {
        heard: Heard,
        decode_ms: u64,
        queue_ms: u64,
    },
    Failed {
        trouble: Trouble,
        decode_ms: u64,
        queue_ms: u64,
    },
    Expired,
    Skipped,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Note {
    Vulkan { reason: &'static str },
    Incomplete(Trouble),
    Restarting(Trouble),
    Recovered,
    GaveUp(Trouble),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Job {
    id: JobId,
    submitted: Time,
    expires: Time,
    preview: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Running {
    job: Job,
    started: Time,
    cancelled: bool,
    withdrawn: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Stop {
    Asked { until: Time },
    Killed { until: Time },
    Stuck,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Phase {
    Empty,
    Looking {
        until: Time,
    },
    Fetching {
        until: Time,
    },
    Loading {
        route: Route,
        until: Time,
    },
    Ready {
        route: Route,
        running: Option<Running>,
    },
    Stopping(Stop),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Seat {
    Waiting { since: Time },
    Seated,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Tenant {
    id: TenantId,
    setup: Setup,
    seat: Seat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Empty,
    Looking,
    Fetching,
    Loading(Route),
    Ready(Route),
    Stopping,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Desk {
    place: Place,
    phase: Phase,
    setup: Option<Setup>,
    tenants: Vec<Tenant>,
    holds: BTreeMap<u64, Setup>,
    releasing: Vec<u64>,
    queue: Vec<Job>,
    gpus: Option<Arc<[Gpu]>>,
    without_cuda: BTreeMap<Arc<str>, &'static str>,
    repairs: u8,
    looks: bool,
    unloads: bool,
    idle_since: Option<Time>,
    failure: Option<Trouble>,
}

impl Desk {
    pub fn new(place: Place) -> Self {
        Self {
            place,
            phase: Phase::Empty,
            setup: None,
            tenants: Vec::new(),
            holds: BTreeMap::new(),
            releasing: Vec::new(),
            queue: Vec::new(),
            gpus: None,
            without_cuda: BTreeMap::new(),
            repairs: 0,
            looks: false,
            unloads: false,
            idle_since: None,
            failure: None,
        }
    }

    pub fn stage(&self) -> Stage {
        match &self.phase {
            Phase::Empty => Stage::Empty,
            Phase::Looking { .. } => Stage::Looking,
            Phase::Fetching { .. } => Stage::Fetching,
            Phase::Loading { route, .. } => Stage::Loading(*route),
            Phase::Ready { route, .. } => Stage::Ready(*route),
            Phase::Stopping(_) => Stage::Stopping,
        }
    }

    pub fn setup(&self) -> Option<&Setup> {
        self.setup.as_ref()
    }

    pub fn gpus(&self) -> Option<&Arc<[Gpu]>> {
        self.gpus.as_ref()
    }

    pub fn failure(&self) -> Option<&Trouble> {
        self.failure.as_ref()
    }

    pub fn next_wake(&self) -> Option<Time> {
        let phase = match &self.phase {
            Phase::Looking { until }
            | Phase::Fetching { until }
            | Phase::Loading { until, .. }
            | Phase::Stopping(Stop::Asked { until } | Stop::Killed { until }) => Some(*until),
            Phase::Ready { running, .. } => running
                .as_ref()
                .map(|running| running.started.after(DECODE_LIMIT_MS)),
            Phase::Empty | Phase::Stopping(Stop::Stuck) => None,
        };
        let expiry = self.queue.iter().map(|job| job.expires);
        let switches = self
            .outsiders()
            .map(|(_, since)| since.after(SWITCH_LIMIT_MS));
        let idle = self.idle_since.map(|since| since.after(KEEP_MS));
        expiry.chain(switches).chain(phase).chain(idle).min()
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        self.expire(now, &mut effects);
        match event {
            Event::OpenAtOnce { tenant, setup } if self.serves_other_than(&setup) => {
                let trouble = Trouble::new("model_change_requires_quiesce");
                effects.push(Effect::Refused(tenant, trouble));
            }
            Event::Open { tenant, setup } | Event::OpenAtOnce { tenant, setup } => {
                self.failure = None;
                self.tenants.push(Tenant {
                    id: tenant,
                    setup,
                    seat: Seat::Waiting { since: now },
                });
            }
            Event::Submit {
                job,
                expires,
                preview,
            } => self.submit(now, job, expires, preview, &mut effects),
            Event::Withdraw(job) => {
                self.queue.retain(|queued| queued.id != job);
                if let Some(running) = self.running_mut().filter(|running| running.job.id == job) {
                    running.withdrawn = true;
                    cancel(running, &mut effects);
                }
            }
            Event::Leave(tenant) => self.leave(tenant, &mut effects),
            Event::Hold { by, setup } => {
                self.unloads = self.setup.as_ref() != Some(&setup);
                self.holds.insert(by, setup);
            }
            Event::LetGo { by, returning } => {
                if self.holds.remove(&by).is_some() {
                    self.unloads = !returning;
                }
            }
            Event::Release { number, model } => self.release(number, model, &mut effects),
            Event::Look => self.looks |= self.gpus.is_none() || self.phase == Phase::Empty,
            Event::Found(gpus) => {
                self.gpus = Some(gpus);
                self.looks = false;
                if matches!(self.phase, Phase::Looking { .. }) {
                    let held = || self.setup.clone().filter(|_| self.is_held());
                    match self.next_setup().or_else(held) {
                        Some(setup) => self.begin(now, setup, true, &mut effects),
                        None => self.stop(now, &mut effects),
                    }
                }
            }
            Event::Fetched(ready) => {
                if matches!(self.phase, Phase::Fetching { .. }) {
                    if ready {
                        effects.push(Effect::Spawn(Route::Cuda));
                        if let Some(model) = self.setup.as_ref().map(|setup| setup.model) {
                            self.load(now, Route::Cuda, model, &mut effects);
                        }
                    } else {
                        self.avoid_cuda("preparation_failed");
                        self.phase = Phase::Empty;
                    }
                }
            }
            Event::Loaded => {
                if let Phase::Loading { route, .. } = self.phase {
                    self.phase = Phase::Ready {
                        route,
                        running: None,
                    };
                }
            }
            Event::Refused(trouble) => {
                if self.gave_way(trouble, &mut effects) {
                    self.stop(now, &mut effects);
                }
            }
            Event::Answered(answer) => self.answered(now, answer, &mut effects),
            Event::Exited(trouble) => {
                if let Some(running) = self.take_running() {
                    self.fail(now, &running, trouble.clone(), &mut effects);
                    self.broke(trouble, &mut effects);
                } else if matches!(self.phase, Phase::Ready { .. }) {
                    self.broke(trouble, &mut effects);
                } else {
                    self.gave_way(trouble, &mut effects);
                }
                self.phase = Phase::Empty;
                self.idle_since = None;
                self.answer_releases(true, &mut effects);
            }
            Event::Tick => {}
        }
        self.overdue(now, &mut effects);
        self.settle(now, &mut effects);
        effects
    }

    fn submit(
        &mut self,
        now: Time,
        id: JobId,
        expires: Time,
        preview: bool,
        effects: &mut Vec<Effect>,
    ) {
        let Some(tenant) = self.tenants.iter().find(|tenant| tenant.id == id.tenant) else {
            return;
        };
        let job = Job {
            id,
            submitted: now,
            expires,
            preview,
        };
        if preview {
            let free = matches!(self.phase, Phase::Ready { running: None, .. });
            if !free || tenant.seat != Seat::Seated || !self.queue.is_empty() {
                effects.push(Effect::Answer(id, Answer::Skipped));
                return;
            }
        } else if expires <= now {
            effects.push(Effect::Answer(id, Answer::Expired));
            return;
        } else if let Some(running) = self.running_mut().filter(|running| running.job.preview) {
            cancel(running, effects);
        }
        self.queue.push(job);
    }

    fn leave(&mut self, id: TenantId, effects: &mut Vec<Effect>) {
        self.queue.retain(|job| job.id.tenant != id);
        self.tenants.retain(|tenant| tenant.id != id);
        if let Some(running) = self
            .running_mut()
            .filter(|running| running.job.id.tenant == id)
        {
            running.withdrawn = true;
            cancel(running, effects);
        }
    }

    fn release(&mut self, number: u64, model: Model, effects: &mut Vec<Effect>) {
        let ours = self
            .setup
            .as_ref()
            .is_some_and(|setup| setup.model.id() == model.id());
        let stopping = matches!(self.phase, Phase::Stopping(_));
        let unopened = matches!(self.phase, Phase::Empty | Phase::Looking { .. });
        let used = self
            .tenants
            .iter()
            .any(|tenant| tenant.setup.model.id() == model.id())
            || ours && !stopping && self.phase != Phase::Empty && self.is_held();
        if used {
            effects.push(Effect::Released(number, false));
        } else if ours && !unopened {
            self.unloads = true;
            self.releasing.push(number);
        } else {
            effects.push(Effect::Released(number, true));
        }
    }

    fn answer_releases(&mut self, gone: bool, effects: &mut Vec<Effect>) {
        effects.extend(
            self.releasing
                .drain(..)
                .map(|number| Effect::Released(number, gone)),
        );
    }

    fn serves_other_than(&self, setup: &Setup) -> bool {
        let tenants = self.tenants.iter().map(|tenant| &tenant.setup);
        tenants.chain(self.holds.values()).any(|used| used != setup)
    }

    fn is_held(&self) -> bool {
        self.holds
            .values()
            .any(|held| self.setup.as_ref() == Some(held))
    }

    fn answered(&mut self, now: Time, answer: Result<Heard, Trouble>, effects: &mut Vec<Effect>) {
        let Some(running) = self.take_running() else {
            return;
        };
        match answer {
            Ok(heard) => {
                if std::mem::take(&mut self.repairs) > 0 {
                    effects.push(Effect::Note(Note::Recovered));
                }
                if !running.withdrawn {
                    let answer = Answer::Heard {
                        heard,
                        decode_ms: now.since(running.started),
                        queue_ms: running.started.since(running.job.submitted),
                    };
                    effects.push(Effect::Answer(running.job.id, answer));
                }
            }
            Err(trouble) if running.cancelled && &*trouble.code == "cancelled" => {
                if !running.withdrawn {
                    effects.push(Effect::Answer(running.job.id, Answer::Skipped));
                }
            }
            Err(trouble) => {
                self.fail(now, &running, trouble.clone(), effects);
                if self.place == Place::Gpu
                    && &*trouble.code == "decode_failure"
                    && trouble.native.as_ref().is_some_and(|(reason, _)| {
                        matches!(&**reason, "output_repetition" | "output_truncated")
                    })
                {
                    effects.push(Effect::Note(Note::Incomplete(trouble)));
                } else {
                    self.broke(trouble, effects);
                    self.stop(now, effects);
                }
            }
        }
    }

    fn overdue(&mut self, now: Time, effects: &mut Vec<Effect>) {
        match &self.phase {
            Phase::Looking { until } | Phase::Loading { until, .. } if *until <= now => {
                self.gave_way(Trouble::new("worker_start_timeout"), effects);
                self.kill(now, effects);
            }
            Phase::Fetching { until } if *until <= now => {
                effects.push(Effect::DropFetch);
                self.avoid_cuda("preparation_failed");
                self.phase = Phase::Empty;
            }
            Phase::Ready {
                running: Some(running),
                ..
            } if running.started.after(DECODE_LIMIT_MS) <= now => {
                if let Some(running) = self.take_running() {
                    let trouble = Trouble::new("local_decode_timeout");
                    self.fail(now, &running, trouble.clone(), effects);
                    self.broke(trouble, effects);
                    self.kill(now, effects);
                }
            }
            Phase::Stopping(Stop::Asked { until }) if *until <= now => self.kill(now, effects),
            Phase::Stopping(Stop::Killed { until }) if *until <= now => {
                self.phase = Phase::Stopping(Stop::Stuck);
            }
            _ => {}
        }
        let late: Vec<_> = self
            .outsiders()
            .filter(|(_, since)| since.after(SWITCH_LIMIT_MS) <= now)
            .map(|(tenant, _)| tenant)
            .collect();
        for tenant in late {
            self.dismiss(
                tenant,
                &Trouble::new("model_change_requires_quiesce"),
                effects,
            );
        }
    }

    fn settle(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if self.phase == Phase::Stopping(Stop::Stuck) {
            self.dismiss_all(&Trouble::new("worker_cleanup_failed"), effects);
            self.answer_releases(false, effects);
            return;
        }
        if self.phase == Phase::Empty {
            if let Some(setup) = self.next_setup() {
                self.begin(now, setup, false, effects);
            } else {
                self.setup = None;
                if self.looks {
                    self.look(now, effects);
                }
            }
        }
        let wanted = self
            .tenants
            .iter()
            .any(|tenant| self.setup.as_ref() == Some(&tenant.setup))
            || self.is_held();
        if !wanted {
            self.repairs = 0;
        }
        let busy = self.running_mut().is_some();
        match self.phase {
            Phase::Looking { .. } if self.tenants.is_empty() && !wanted && !self.looks => {
                self.stop(now, effects);
            }
            Phase::Fetching { .. } if !wanted => {
                effects.push(Effect::DropFetch);
                self.phase = Phase::Empty;
                self.settle(now, effects);
            }
            Phase::Loading { .. } if !wanted => self.stop(now, effects),
            Phase::Ready { .. } if wanted => {
                self.idle_since = None;
                self.seat(effects);
                self.dispatch(now, effects);
            }
            Phase::Ready { .. } => {
                let since = *self.idle_since.get_or_insert(now);
                let kept = self.place == Place::Cpu
                    && !self.unloads
                    && self.tenants.is_empty()
                    && now < since.after(KEEP_MS);
                if !kept && busy {
                    self.kill(now, effects);
                } else if !kept {
                    self.stop(now, effects);
                }
            }
            _ => {}
        }
    }

    fn seat(&mut self, effects: &mut Vec<Effect>) {
        for tenant in &mut self.tenants {
            if matches!(tenant.seat, Seat::Waiting { .. })
                && self.setup.as_ref() == Some(&tenant.setup)
            {
                tenant.seat = Seat::Seated;
                effects.push(Effect::Opened(tenant.id));
            }
        }
    }

    fn dispatch(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let Phase::Ready { running, .. } = &mut self.phase else {
            return;
        };
        if running.is_some() {
            return;
        }
        let tenants = &self.tenants;
        let first = self
            .queue
            .iter()
            .enumerate()
            .filter(|(_, job)| {
                tenants
                    .iter()
                    .any(|tenant| tenant.id == job.id.tenant && tenant.seat == Seat::Seated)
            })
            .min_by_key(|(_, job)| job.expires)
            .map(|(index, _)| index);
        if let Some(index) = first {
            let job = self.queue.remove(index);
            effects.push(Effect::Decode(job.id));
            *running = Some(Running {
                job,
                started: now,
                cancelled: false,
                withdrawn: false,
            });
        }
    }

    fn begin(&mut self, now: Time, setup: Setup, alive: bool, effects: &mut Vec<Effect>) {
        let device = setup.device.clone();
        let model = setup.model;
        self.setup = Some(setup);
        self.looks = false;
        let route = match (self.place, &self.gpus) {
            (Place::Cpu, _) => Route::Cpu,
            (Place::Gpu, None) => return self.look(now, effects),
            (Place::Gpu, Some(gpus)) => match self.cuda(gpus, &device) {
                Ok(_) => Route::Cuda,
                Err(reason) => {
                    if let Some(reason) = reason {
                        effects.push(Effect::Note(Note::Vulkan { reason }));
                    }
                    Route::Vulkan
                }
            },
        };
        if route == Route::Cuda {
            if alive {
                self.stop(now, effects);
            } else {
                effects.push(Effect::Fetch);
                self.phase = Phase::Fetching {
                    until: now.after(FETCH_LIMIT_MS),
                };
            }
            return;
        }
        if !alive {
            effects.push(Effect::Spawn(route));
        }
        self.load(now, route, model, effects);
    }

    fn look(&mut self, now: Time, effects: &mut Vec<Effect>) {
        effects.push(Effect::Spawn(Route::Vulkan));
        effects.push(Effect::Look);
        self.phase = Phase::Looking {
            until: now.after(LOOK_LIMIT_MS),
        };
    }

    fn load(&mut self, now: Time, route: Route, model: Model, effects: &mut Vec<Effect>) {
        let limit = if matches!(model, Model::Tiny(..)) {
            200_000
        } else if model == Model::Kanaria {
            KANARIA_LOAD_LIMIT_MS
        } else {
            LOAD_LIMIT_MS
        };
        effects.push(Effect::Load(route, model));
        self.phase = Phase::Loading {
            route,
            until: now.after(limit),
        };
    }

    fn stop(&mut self, now: Time, effects: &mut Vec<Effect>) {
        effects.push(Effect::Close);
        self.idle_since = None;
        self.phase = Phase::Stopping(Stop::Asked {
            until: now.after(GRACE_MS),
        });
    }

    fn kill(&mut self, now: Time, effects: &mut Vec<Effect>) {
        effects.push(Effect::Kill);
        self.idle_since = None;
        self.phase = Phase::Stopping(Stop::Killed {
            until: now.after(KILL_LIMIT_MS),
        });
    }

    fn gave_way(&mut self, trouble: Trouble, effects: &mut Vec<Effect>) -> bool {
        match self.phase {
            Phase::Looking { .. } => {
                self.looks = false;
                self.give_up(&trouble, effects);
                self.dismiss_all(&trouble, effects);
            }
            Phase::Loading {
                route: Route::Cuda, ..
            } => self.avoid_cuda(if &*trouble.code == NOT_LAUNCHED {
                "launch_failed"
            } else {
                "activation_failed"
            }),
            Phase::Loading { .. } => self.give_up(&trouble, effects),
            _ => return false,
        }
        true
    }

    fn broke(&mut self, trouble: Trouble, effects: &mut Vec<Effect>) {
        if self.next_setup().is_none() {
            return;
        }
        let on_cuda = self.stage() == Stage::Ready(Route::Cuda);
        let allowed = match &*trouble.code {
            "out_of_memory" | "backend_failure" if !on_cuda => 0,
            "decode_failure" if self.place == Place::Cpu => 2,
            _ => 1,
        };
        if self.repairs >= allowed {
            self.give_up(&trouble, effects);
            return;
        }
        if on_cuda {
            self.avoid_cuda("decode_failed");
        }
        self.repairs += 1;
        effects.push(Effect::Note(Note::Restarting(trouble)));
    }

    fn give_up(&mut self, trouble: &Trouble, effects: &mut Vec<Effect>) {
        effects.push(Effect::Note(Note::GaveUp(trouble.clone())));
        self.failure = Some(trouble.clone());
        self.without_cuda.clear();
        self.repairs = 0;
        let here: Vec<_> = self
            .tenants
            .iter()
            .filter(|tenant| self.setup.as_ref() == Some(&tenant.setup))
            .map(|tenant| tenant.id)
            .collect();
        for tenant in here {
            self.dismiss(tenant, trouble, effects);
        }
    }

    fn dismiss_all(&mut self, trouble: &Trouble, effects: &mut Vec<Effect>) {
        while let Some(tenant) = self.tenants.first() {
            self.dismiss(tenant.id, trouble, effects);
        }
    }

    fn dismiss(&mut self, id: TenantId, trouble: &Trouble, effects: &mut Vec<Effect>) {
        if let Some(index) = self.tenants.iter().position(|tenant| tenant.id == id) {
            self.queue.retain(|job| job.id.tenant != id);
            effects.push(match self.tenants.remove(index).seat {
                Seat::Waiting { .. } => Effect::Refused(id, trouble.clone()),
                Seat::Seated => Effect::Evicted(id, trouble.clone()),
            });
        }
    }

    fn fail(&mut self, now: Time, running: &Running, trouble: Trouble, effects: &mut Vec<Effect>) {
        if !running.withdrawn {
            let answer = Answer::Failed {
                trouble,
                decode_ms: now.since(running.started),
                queue_ms: running.started.since(running.job.submitted),
            };
            effects.push(Effect::Answer(running.job.id, answer));
        }
    }

    fn expire(&mut self, now: Time, effects: &mut Vec<Effect>) {
        self.queue.retain(|job| {
            let expired = job.expires <= now;
            if expired {
                effects.push(Effect::Answer(job.id, Answer::Expired));
            }
            !expired
        });
    }

    fn cuda(&self, gpus: &[Gpu], device: &str) -> Result<Arc<str>, Option<&'static str>> {
        let target = gpu::cuda_target(gpus, device)?;
        match self.without_cuda.get(&target) {
            Some(reason) => Err(Some(reason)),
            None => Ok(target),
        }
    }

    fn avoid_cuda(&mut self, reason: &'static str) {
        let target = self
            .gpus
            .as_ref()
            .zip(self.setup.as_ref())
            .and_then(|(gpus, setup)| gpu::cuda_target(gpus, &setup.device).ok());
        if let Some(target) = target {
            self.without_cuda.insert(target, reason);
        }
    }

    fn next_setup(&self) -> Option<Setup> {
        let seated = self
            .tenants
            .iter()
            .find(|tenant| tenant.seat == Seat::Seated);
        let waiting = || {
            self.tenants
                .iter()
                .find(|tenant| matches!(tenant.seat, Seat::Waiting { .. }))
        };
        seated.or_else(waiting).map(|tenant| tenant.setup.clone())
    }

    fn outsiders(&self) -> impl Iterator<Item = (TenantId, Time)> {
        self.tenants
            .iter()
            .filter(|tenant| {
                let other = |setup: &Setup| *setup != tenant.setup;
                self.setup.as_ref().is_some_and(other)
            })
            .filter_map(|tenant| match tenant.seat {
                Seat::Waiting { since } => Some((tenant.id, since)),
                Seat::Seated => None,
            })
    }

    fn running_mut(&mut self) -> Option<&mut Running> {
        match &mut self.phase {
            Phase::Ready { running, .. } => running.as_mut(),
            _ => None,
        }
    }

    fn take_running(&mut self) -> Option<Running> {
        match &mut self.phase {
            Phase::Ready { running, .. } => running.take(),
            _ => None,
        }
    }
}

fn cancel(running: &mut Running, effects: &mut Vec<Effect>) {
    if !running.cancelled {
        running.cancelled = true;
        effects.push(Effect::Cancel(running.job.id));
    }
}

#[cfg(test)]
mod tiny_lifecycle {
    use super::*;

    fn tiny(language: &str) -> Model {
        Model::chosen("local_tinyasr", language).unwrap()
    }

    fn open(tenant: TenantId, language: &'static str) -> Event {
        Event::Open {
            tenant,
            setup: Setup {
                model: tiny(language),
                device: "cpu".into(),
                words: [].into(),
            },
        }
    }

    #[test]
    fn a_shared_pack_cannot_be_released_by_another_language() {
        let mut desk = Desk::new(Place::Cpu);
        desk.on_event(Time(0), open(1, "es"));
        desk.on_event(Time(1), Event::Loaded);
        let release = |model| Event::Release { number: 2, model };
        assert!(
            desk.on_event(Time(2), release(tiny("en")))
                .contains(&Effect::Released(2, false))
        );
        assert!(
            desk.on_event(Time(3), release(tiny("ja")))
                .contains(&Effect::Released(2, true))
        );
    }

    #[test]
    fn withdrawn_audio_cannot_answer_the_next_job() {
        let mut desk = Desk::new(Place::Cpu);
        desk.on_event(Time(0), open(1, "en"));
        desk.on_event(Time(1), Event::Loaded);
        let first = JobId {
            tenant: 1,
            number: 1,
        };
        let next = JobId {
            tenant: 1,
            number: 2,
        };
        let submit = |job| Event::Submit {
            job,
            expires: Time(1000),
            preview: false,
        };
        assert!(
            desk.on_event(Time(2), submit(first))
                .contains(&Effect::Decode(first))
        );
        assert!(
            desk.on_event(Time(3), Event::Withdraw(first))
                .contains(&Effect::Cancel(first))
        );
        assert!(
            !desk
                .on_event(Time(4), submit(next))
                .contains(&Effect::Decode(next))
        );
        let result = Event::Answered(Ok(Heard {
            text: "stale".into(),
            language: None,
            took: Duration::ZERO,
        }));
        let effects = desk.on_event(Time(5), result);
        assert!(!effects.iter().any(|e| matches!(e, Effect::Answer(..))));
        assert!(effects.contains(&Effect::Decode(next)));
    }

    #[test]
    fn restart_reloads_the_same_language_and_switch_waits_for_exit() {
        let mut desk = Desk::new(Place::Cpu);
        desk.on_event(Time(0), open(1, "ja"));
        desk.on_event(Time(1), Event::Loaded);
        let exit = Event::Exited(Trouble::new("worker_closed"));
        let effects = desk.on_event(Time(2), exit.clone());
        assert!(effects.contains(&Effect::Load(Route::Cpu, tiny("ja"))));
        desk.on_event(Time(3), Event::Loaded);
        desk.on_event(Time(4), Event::Leave(1));
        let effects = desk.on_event(Time(5), open(2, "ko"));
        assert!(effects.contains(&Effect::Close));
        assert!(!effects.contains(&Effect::Spawn(Route::Cpu)));
        assert!(
            desk.on_event(Time(6), exit)
                .contains(&Effect::Load(Route::Cpu, tiny("ko")))
        );
        desk.on_event(Time(7), Event::Loaded);
        desk.on_event(Time(8), Event::Leave(2));
        assert!(
            desk.on_event(Time(8 + KEEP_MS), Event::Tick)
                .contains(&Effect::Close)
        );
    }
}
