use std::collections::BTreeMap;
use std::sync::Arc;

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
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Open {
        tenant: TenantId,
        setup: Setup,
    },
    Submit {
        job: JobId,
        expires: Time,
        preview: bool,
    },
    Withdraw(JobId),
    Leave {
        tenant: TenantId,
        at_once: bool,
    },
    Unload,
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
    Load(Route),
    Decode(JobId),
    Cancel(JobId),
    Close,
    Kill,
    Opened(TenantId),
    Refused(TenantId, Trouble),
    Evicted(TenantId, Trouble),
    Gone(TenantId),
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
    Leaving,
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
    queue: Vec<Job>,
    gpus: Option<Arc<[Gpu]>>,
    without_cuda: BTreeMap<Arc<str>, &'static str>,
    repairing: bool,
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
            queue: Vec::new(),
            gpus: None,
            without_cuda: BTreeMap::new(),
            repairing: false,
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

    pub fn serves(&self, model: Model) -> bool {
        self.tenants
            .iter()
            .any(|tenant| tenant.setup.model == model)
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
            Event::Open { tenant, setup } => {
                self.failure = None;
                self.unloads = false;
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
            Event::Leave { tenant, at_once } => self.leave(now, tenant, at_once, &mut effects),
            Event::Unload => self.unloads = self.tenants.is_empty(),
            Event::Look => self.looks = self.gpus.is_none() || self.phase == Phase::Empty,
            Event::Found(gpus) => {
                self.gpus = Some(gpus);
                self.looks = false;
                if matches!(self.phase, Phase::Looking { .. }) {
                    match self.next_setup() {
                        Some(setup) => self.begin(now, setup, true, &mut effects),
                        None => self.stop(now, &mut effects),
                    }
                }
            }
            Event::Fetched(ready) => {
                if matches!(self.phase, Phase::Fetching { .. }) {
                    if ready {
                        effects.push(Effect::Spawn(Route::Cuda));
                        self.load(now, Route::Cuda, &mut effects);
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
                self.unloads = false;
                self.idle_since = None;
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

    fn leave(&mut self, now: Time, id: TenantId, at_once: bool, effects: &mut Vec<Effect>) {
        self.queue.retain(|job| job.id.tenant != id);
        let shared = self
            .tenants
            .iter()
            .any(|tenant| tenant.id != id && tenant.seat == Seat::Seated);
        if let Some(tenant) = self.tenants.iter_mut().find(|tenant| tenant.id == id) {
            tenant.seat = Seat::Leaving;
        }
        if let Some(running) = self
            .running_mut()
            .filter(|running| running.job.id.tenant == id)
        {
            running.withdrawn = true;
            if at_once && !shared {
                self.kill(now, effects);
            } else {
                cancel(running, effects);
            }
        }
    }

    fn answered(&mut self, now: Time, answer: Result<Heard, Trouble>, effects: &mut Vec<Effect>) {
        let Some(running) = self.take_running() else {
            return;
        };
        match answer {
            Ok(heard) => {
                if std::mem::take(&mut self.repairing) {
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
                self.broke(trouble, effects);
                self.stop(now, effects);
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
            return;
        }
        if !matches!(
            self.phase,
            Phase::Stopping(_)
                | Phase::Ready {
                    running: Some(_),
                    ..
                }
        ) {
            self.tenants.retain(|tenant| {
                let leaves = tenant.seat == Seat::Leaving;
                if leaves {
                    effects.push(Effect::Gone(tenant.id));
                }
                !leaves
            });
        }
        if self.phase == Phase::Empty {
            if let Some(setup) = self.next_setup() {
                self.begin(now, setup, false, effects);
            } else if self.looks {
                self.look(now, effects);
            } else {
                self.setup = None;
            }
        }
        let wanted = self
            .tenants
            .iter()
            .any(|tenant| self.setup.as_ref() == Some(&tenant.setup));
        match self.phase {
            Phase::Looking { .. } if self.tenants.is_empty() && !self.looks => {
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
                if !kept {
                    self.stop(now, effects);
                }
            }
            _ => {}
        }
    }

    fn seat(&mut self, effects: &mut Vec<Effect>) {
        let mut alone = !self
            .tenants
            .iter()
            .any(|tenant| tenant.seat == Seat::Seated);
        for tenant in &mut self.tenants {
            if matches!(tenant.seat, Seat::Waiting { .. })
                && self.setup.as_ref() == Some(&tenant.setup)
            {
                if std::mem::take(&mut alone) {
                    self.repairing = false;
                }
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
        self.load(now, route, effects);
    }

    fn look(&mut self, now: Time, effects: &mut Vec<Effect>) {
        effects.push(Effect::Spawn(Route::Vulkan));
        effects.push(Effect::Look);
        self.phase = Phase::Looking {
            until: now.after(LOOK_LIMIT_MS),
        };
    }

    fn load(&mut self, now: Time, route: Route, effects: &mut Vec<Effect>) {
        let kanaria = self
            .setup
            .as_ref()
            .is_some_and(|setup| setup.model == Model::Kanaria);
        let limit = if kanaria {
            KANARIA_LOAD_LIMIT_MS
        } else {
            LOAD_LIMIT_MS
        };
        effects.push(Effect::Load(route));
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
        if self.repairing {
            self.give_up(&trouble, effects);
            return;
        }
        if let Phase::Ready {
            route: Route::Cuda, ..
        } = self.phase
        {
            self.avoid_cuda("decode_failed");
        }
        self.repairing = true;
        effects.push(Effect::Note(Note::Restarting(trouble)));
    }

    fn give_up(&mut self, trouble: &Trouble, effects: &mut Vec<Effect>) {
        effects.push(Effect::Note(Note::GaveUp(trouble.clone())));
        self.failure = Some(trouble.clone());
        self.without_cuda.clear();
        self.repairing = false;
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
                Seat::Leaving => Effect::Gone(id),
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
            .filter(|tenant| self.setup.as_ref() != Some(&tenant.setup))
            .filter_map(|tenant| match tenant.seat {
                Seat::Waiting { since } => Some((tenant.id, since)),
                Seat::Seated | Seat::Leaving => None,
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
