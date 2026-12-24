use std::collections::VecDeque;
use std::sync::Arc;

use puripuly_base::Time;
use puripuly_models::Package;

use crate::choice::{Model, Prefix, Reason, Route, Selection};
use crate::llama::Reply;
use crate::slot::{Fate, Heard, Slot, Task, View};
use crate::trouble::Trouble;

pub const SLOTS: usize = 3;
pub const START_LIMIT_MS: u64 = 120_000;
pub const STOP_LIMIT_MS: u64 = 10_000;
pub const LINGER_MS: u64 = 10_000;

pub type JobId = u64;
pub type SlotId = usize;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wanted {
    pub selection: Selection,
    pub prefix: Arc<Prefix>,
    pub download: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub id: JobId,
    pub selection: Selection,
    pub prefix: Arc<Prefix>,
    pub preview: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Examined {
    RunsCuda,
    VulkanOnly,
    NotIdentified,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Want(Wanted),
    Unwant { linger: bool },
    Cancel,
    Vacate(Package),
    Ask(Job),
    Withdraw(JobId),
    Fetched(Result<(), Trouble>),
    Examined(Result<Examined, Trouble>),
    CudaFetched(Result<bool, Trouble>),
    Started,
    Gone(Trouble),
    Heard(SlotId, Heard),
    Seen(SlotId, View),
    Close,
    Tick,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Fetch {
        model: Model,
        download: bool,
    },
    Examine,
    FetchCuda {
        download: bool,
    },
    DropWork {
        download: Option<Package>,
        for_good: bool,
    },
    Start(Route),
    Kill,
    Do(SlotId, Task),
    HangUp(SlotId),
    Look(SlotId),
    Answer(JobId, Result<Arc<Reply>, Trouble>),
    Prepared(Result<(), Trouble>),
    Vacated(Package, bool),
    Recovered {
        trouble: Trouble,
        route: Route,
        reason: Reason,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    Model,
    Gpu,
    Cuda,
}

#[derive(Clone, Debug, PartialEq)]
enum Next {
    Nothing,
    FallBack(Trouble, Failed),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failed {
    Start,
    WarmUp,
}

#[derive(Clone, Debug, PartialEq)]
enum Phase {
    Off,
    Getting(Work),
    Starting { until: Time },
    Up,
    Stopping { until: Option<Time>, next: Next },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Off,
    Getting(Work),
    Starting,
    Up,
    Stopping,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum Outcome {
    #[default]
    None,
    Failed(Trouble),
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Demand {
    wanted: Wanted,
    pending: bool,
}

#[derive(Clone, Debug)]
pub struct Machine {
    phase: Phase,
    setup: Option<Selection>,
    downloading: Option<Package>,
    route: Route,
    reason: Option<Reason>,
    slots: [Slot; SLOTS],
    uses: u64,
    leaving: Option<Next>,
    cuda_broke: Option<Selection>,
    demand: Option<Demand>,
    queue: VecDeque<Job>,
    vacating: Vec<Package>,
    unused_since: Option<Time>,
    outcome: Outcome,
    closing: bool,
}

impl Default for Machine {
    fn default() -> Self {
        Self {
            phase: Phase::Off,
            setup: None,
            downloading: None,
            route: Route::Cpu,
            reason: None,
            slots: std::array::from_fn(Slot::new),
            uses: 0,
            leaving: None,
            cuda_broke: None,
            demand: None,
            queue: VecDeque::new(),
            vacating: Vec::new(),
            unused_since: None,
            outcome: Outcome::None,
            closing: false,
        }
    }
}

impl Machine {
    pub fn progress(&self) -> Progress {
        match self.phase {
            Phase::Off => Progress::Off,
            Phase::Getting(work) => Progress::Getting(work),
            Phase::Starting { .. } => Progress::Starting,
            Phase::Up => Progress::Up,
            Phase::Stopping { .. } => Progress::Stopping,
        }
    }

    pub fn wanted(&self) -> Option<&Wanted> {
        self.demand.as_ref().map(|demand| &demand.wanted)
    }

    pub fn is_needed(&self) -> bool {
        self.demand.is_some() && !matches!(self.outcome, Outcome::Failed(_))
    }

    pub fn is_preparing(&self) -> bool {
        self.demand.as_ref().is_some_and(|demand| demand.pending)
    }

    pub fn serves(&self) -> Option<(&Selection, Route)> {
        let setup = self.setup.as_ref()?;
        (self.phase == Phase::Up && self.leaving.is_none()).then_some((setup, self.route))
    }

    pub fn setup(&self) -> Option<&Selection> {
        self.setup.as_ref().filter(|_| self.phase != Phase::Off)
    }

    pub fn route(&self) -> Route {
        self.route
    }

    pub fn reason(&self) -> Option<Reason> {
        self.reason
    }

    pub fn outcome(&self) -> &Outcome {
        &self.outcome
    }

    pub fn is_closed(&self) -> bool {
        self.closing && matches!(self.phase, Phase::Off | Phase::Stopping { until: None, .. })
    }

    pub fn next_wake(&self) -> Option<Time> {
        let phase = match self.phase {
            Phase::Starting { until } => Some(until),
            Phase::Stopping { until, .. } => until,
            _ => None,
        };
        let unused = self.unused_since.map(|since| since.after(LINGER_MS));
        let slots = self.slots.iter().filter_map(Slot::next_wake);
        slots.chain(phase).chain(unused).min()
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Want(wanted) => self.want(wanted, &mut effects),
            Event::Unwant { linger } => {
                self.outcome = Outcome::None;
                if !linger || self.is_preparing() {
                    self.release(now, Trouble::Released, &mut effects);
                }
                self.demand = None;
            }
            Event::Cancel => {
                if self.is_preparing() {
                    self.release(now, Trouble::Cancelled, &mut effects);
                    self.outcome = Outcome::Cancelled;
                }
            }
            Event::Vacate(package) => {
                if self.uses(package) && !self.is_needed() {
                    self.abandon(now, &Trouble::Released, &mut effects);
                    self.cuda_broke = None;
                }
                self.vacating.push(package);
            }
            Event::Ask(job) => {
                let before = self
                    .queue
                    .iter()
                    .position(|waiting| waiting.preview && !job.preview);
                self.queue.insert(before.unwrap_or(self.queue.len()), job);
            }
            Event::Withdraw(job) => {
                self.queue.retain(|waiting| waiting.id != job);
                if let Some(slot) = self.slots.iter_mut().find(|slot| slot.job() == Some(job)) {
                    slot.withdraw(now, &mut effects);
                }
            }
            Event::Fetched(result) => self.fetched(now, result, &mut effects),
            Event::Examined(result) => self.examined(now, result, &mut effects),
            Event::CudaFetched(result) => match result {
                Ok(true) => self.start(now, Route::Cuda, &mut effects),
                Ok(false) => {
                    self.reason = Some(Reason::CudaNotInstalled);
                    self.start(now, Route::Vulkan, &mut effects);
                }
                Err(Trouble::Cancelled) => self.give_up(Trouble::Cancelled, &mut effects),
                Err(trouble) => {
                    self.route = Route::Cuda;
                    self.fall_back(now, trouble, Failed::Start, &mut effects);
                }
            },
            Event::Started => {
                if matches!(self.phase, Phase::Starting { .. }) {
                    self.phase = Phase::Up;
                }
            }
            Event::Gone(trouble) => self.gone(now, trouble, &mut effects),
            Event::Heard(slot, heard) => {
                let fate = self.slots[slot].hear(now, heard, &mut effects);
                self.judge(fate);
            }
            Event::Seen(slot, view) => {
                let fate = self.slots[slot].see(now, view, &mut effects);
                self.judge(fate);
            }
            Event::Close => {
                self.closing = true;
                self.release(now, Trouble::Released, &mut effects);
            }
            Event::Tick => {}
        }
        self.overdue(now, &mut effects);
        self.settle(now, &mut effects);
        self.vacate(&mut effects);
        effects
    }

    fn uses(&self, package: Package) -> bool {
        match (package, &self.phase) {
            (Package::LlamaCuda, Phase::Off) => false,
            (Package::LlamaCuda, Phase::Getting(work)) => *work == Work::Cuda,
            (Package::LlamaCuda, _) => self.route == Route::Cuda,
            _ => self
                .setup()
                .is_some_and(|setup| setup.model().package() == package),
        }
    }

    fn needs(&self, package: Package) -> bool {
        let wanted = self.wanted().filter(|_| self.is_needed());
        wanted.is_some_and(|wanted| match package {
            Package::LlamaCuda => self.uses(package) && wanted.selection.device().is_some(),
            _ => wanted.selection.model().package() == package,
        })
    }

    fn vacate(&mut self, effects: &mut Vec<Effect>) {
        let stuck = matches!(self.phase, Phase::Stopping { until: None, .. });
        for package in std::mem::take(&mut self.vacating) {
            let uses = self.uses(package);
            if self.needs(package) || uses && stuck {
                effects.push(Effect::Vacated(package, false));
            } else if uses {
                self.vacating.push(package);
            } else {
                effects.push(Effect::Vacated(package, true));
            }
        }
    }

    fn want(&mut self, wanted: Wanted, effects: &mut Vec<Effect>) {
        self.outcome = Outcome::None;
        if let Some(demand) = &self.demand
            && demand.pending
            && (&demand.wanted.selection, &demand.wanted.prefix)
                != (&wanted.selection, &wanted.prefix)
        {
            effects.push(Effect::Prepared(Err(Trouble::Superseded)));
        }
        if wanted.download && !self.downloads() && matches!(self.phase, Phase::Getting(_)) {
            self.drop_work(false, effects);
        }
        self.demand = Some(Demand {
            wanted,
            pending: true,
        });
    }

    fn fetched(&mut self, now: Time, result: Result<(), Trouble>, effects: &mut Vec<Effect>) {
        match result {
            Ok(())
                if self
                    .setup
                    .as_ref()
                    .is_some_and(|setup| setup.device().is_some()) =>
            {
                self.phase = Phase::Getting(Work::Gpu);
                self.downloading = None;
                effects.push(Effect::Examine);
            }
            Ok(()) => self.start(now, Route::Cpu, effects),
            Err(trouble) => self.give_up(trouble, effects),
        }
    }

    fn examined(
        &mut self,
        now: Time,
        result: Result<Examined, Trouble>,
        effects: &mut Vec<Effect>,
    ) {
        let found = match result {
            Ok(found) => found,
            Err(trouble) => return self.give_up(trouble, effects),
        };
        if found == Examined::NotIdentified {
            self.reason = Some(Reason::DeviceNotIdentified);
        }
        if self
            .cuda_broke
            .take()
            .is_some_and(|broken| Some(broken) == self.setup)
        {
            self.reason = Some(Reason::CudaBroke);
        } else if found == Examined::RunsCuda {
            let download = self.downloads();
            self.phase = Phase::Getting(Work::Cuda);
            self.downloading = download.then_some(Package::LlamaCuda);
            effects.push(Effect::FetchCuda { download });
            return;
        }
        self.start(now, Route::Vulkan, effects);
    }

    fn gone(&mut self, now: Time, trouble: Trouble, effects: &mut Vec<Effect>) {
        let phase = std::mem::replace(&mut self.phase, Phase::Off);
        let warming = self.slots.iter().any(|slot| slot.warming().is_some());
        let next = match (phase, self.leaving.take()) {
            (Phase::Starting { .. }, _) => Next::FallBack(trouble, Failed::Start),
            (Phase::Up, Some(next @ Next::FallBack(..))) => {
                self.fail_running(&trouble, effects);
                next
            }
            (Phase::Up, _) => {
                self.fail_running(&trouble, effects);
                if warming {
                    Next::FallBack(Trouble::WarmUp(trouble.into()), Failed::WarmUp)
                } else {
                    self.distrust_cuda();
                    Next::Nothing
                }
            }
            (Phase::Stopping { next, .. }, _) => next,
            (Phase::Off | Phase::Getting(_), _) => Next::Nothing,
        };
        self.empty_slots();
        match next {
            Next::Nothing => {}
            Next::FallBack(trouble, failed) => self.fall_back(now, trouble, failed, effects),
        }
    }

    fn judge(&mut self, fate: Fate) {
        match fate {
            Fate::Fine => {}
            Fate::Unsure => {
                self.leaving.get_or_insert(Next::Nothing);
            }
            Fate::NotWarmed(trouble) => {
                self.leaving = Some(Next::FallBack(
                    Trouble::WarmUp(trouble.into()),
                    Failed::WarmUp,
                ));
            }
        }
    }

    fn overdue(&mut self, now: Time, effects: &mut Vec<Effect>) {
        match &mut self.phase {
            Phase::Starting { until } if now >= *until => {
                self.kill(
                    now,
                    Next::FallBack(Trouble::NotReady, Failed::Start),
                    effects,
                );
            }
            Phase::Stopping { until, next } if until.is_some_and(|until| now >= until) => {
                *until = None;
                *next = Next::Nothing;
            }
            _ => {}
        }
        for index in 0..SLOTS {
            let fate = self.slots[index].tick(now, effects);
            self.judge(fate);
        }
    }

    fn settle(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let leaving = self.vacating.iter().copied();
        for package in leaving.collect::<Vec<_>>() {
            if !self.needs(package) {
                let uses = |job: &Job| job.selection.model().package() == package;
                self.refuse(uses, &Trouble::Released, effects);
            }
        }
        let target = self.target().cloned();
        if let Some(current) = &target {
            self.refuse(
                |job| job.selection != *current,
                &Trouble::Superseded,
                effects,
            );
        }
        if self.closing {
            self.refuse(|_| true, &Trouble::Released, effects);
        }
        let changed = target.is_some() && target != self.setup;
        if self.phase == Phase::Up
            && self.downloads()
            && self.reason == Some(Reason::CudaNotInstalled)
        {
            self.leaving.get_or_insert(Next::Nothing);
        }
        match self.phase {
            Phase::Off => self.begin(target, effects),
            Phase::Getting(_) | Phase::Starting { .. } if changed || target.is_none() => {
                self.abandon(now, &Trouble::Superseded, effects);
                self.begin(target, effects);
            }
            Phase::Stopping { until: None, .. } => {
                self.disappoint(&Trouble::Unstoppable, effects);
            }
            Phase::Up if changed => self.abandon(now, &Trouble::Superseded, effects),
            Phase::Up if self.leaving.is_some() => {
                if !self.slots.iter().any(Slot::is_busy) {
                    let next = self.leaving.take().unwrap_or(Next::Nothing);
                    if next == Next::Nothing {
                        self.distrust_cuda();
                    }
                    self.kill(now, next, effects);
                }
            }
            Phase::Up => self.hand_out(effects),
            _ => {}
        }
        self.linger(now, effects);
    }

    fn linger(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let used = self.demand.is_some()
            || !self.queue.is_empty()
            || self.slots.iter().any(|slot| slot.job().is_some());
        let remains = match self.phase {
            Phase::Up => true,
            Phase::Off => self.cuda_broke.is_some(),
            _ => false,
        };
        if used || !remains {
            self.unused_since = None;
        } else if now >= self.unused_since.get_or_insert(now).after(LINGER_MS) {
            self.unused_since = None;
            self.cuda_broke = None;
            if self.phase == Phase::Up {
                self.kill(now, Next::Nothing, effects);
            }
        }
    }

    fn hand_out(&mut self, effects: &mut Vec<Effect>) {
        let mut spoken_for = [false; SLOTS];
        if let Some(demand) = &mut self.demand
            && demand.pending
        {
            let prefix = demand.wanted.prefix.clone();
            if self
                .slots
                .iter()
                .any(|slot| slot.resident.as_ref() == Some(&prefix))
            {
                demand.pending = false;
                effects.push(Effect::Prepared(Ok(())));
            } else if !self
                .slots
                .iter()
                .any(|slot| slot.warming() == Some(&prefix))
            {
                if self.is_full() {
                    return;
                }
                let slot = self.pick(None);
                self.slots[slot].warm(prefix, effects);
            }
        }
        let mut waiting = std::mem::take(&mut self.queue);
        while let Some(job) = waiting.pop_front() {
            let ready = self
                .slots
                .iter()
                .any(|slot| slot.is_free() && slot.resident.as_ref() == Some(&job.prefix));
            let warming = (0..SLOTS)
                .find(|&at| !spoken_for[at] && self.slots[at].warming() == Some(&job.prefix));
            if let Some(at) = warming.filter(|_| !ready) {
                spoken_for[at] = true;
                self.queue.push_back(job);
                continue;
            }
            if self.is_full() {
                self.queue.push_back(job);
                self.queue.append(&mut waiting);
                return;
            }
            let at = self.pick(Some(&job.prefix));
            if self.slots[at].resident.as_ref() == Some(&job.prefix) {
                self.slots[at].ask(job.id, effects);
            } else {
                self.slots[at].warm(job.prefix.clone(), effects);
                spoken_for[at] = true;
                self.queue.push_back(job);
            }
        }
    }

    fn is_full(&self) -> bool {
        let busy = self.slots.iter().filter(|slot| slot.is_busy()).count();
        busy >= self.route.at_once()
    }

    fn pick(&mut self, prefix: Option<&Arc<Prefix>>) -> SlotId {
        let free = |slot: &&Slot| slot.is_free();
        let at = self
            .slots
            .iter()
            .filter(free)
            .min_by_key(|slot| {
                let resident = slot.resident.as_ref();
                let fits = prefix.is_some() && resident == prefix;
                let age = if resident.is_some() && !fits {
                    slot.used
                } else {
                    0
                };
                (!fits, resident.is_some(), age)
            })
            .map_or(0, |slot| slot.id);
        self.uses += 1;
        self.slots[at].used = self.uses;
        at
    }

    fn target(&self) -> Option<&Selection> {
        match &self.demand {
            Some(demand) => Some(&demand.wanted.selection),
            None => {
                let newest = self.queue.iter().max_by_key(|job| job.id)?;
                Some(&newest.selection)
            }
        }
    }

    fn downloads(&self) -> bool {
        self.demand
            .as_ref()
            .is_some_and(|demand| demand.pending && demand.wanted.download)
    }

    fn begin(&mut self, target: Option<Selection>, effects: &mut Vec<Effect>) {
        let needed = self.is_preparing() || !self.queue.is_empty();
        if let Some(selection) = target
            && needed
            && self.phase == Phase::Off
        {
            let (model, download) = (selection.model(), self.downloads());
            effects.push(Effect::Fetch { model, download });
            self.downloading = download.then(|| model.package());
            self.setup = Some(selection);
            self.reason = None;
            self.phase = Phase::Getting(Work::Model);
        }
    }

    fn drop_work(&mut self, for_good: bool, effects: &mut Vec<Effect>) {
        effects.push(Effect::DropWork {
            download: self.downloading.take(),
            for_good,
        });
        self.phase = Phase::Off;
    }

    fn start(&mut self, now: Time, route: Route, effects: &mut Vec<Effect>) {
        self.route = route;
        self.phase = Phase::Starting {
            until: now.after(START_LIMIT_MS),
        };
        effects.push(Effect::Start(route));
    }

    fn fall_back(
        &mut self,
        now: Time,
        trouble: Trouble,
        failed: Failed,
        effects: &mut Vec<Effect>,
    ) {
        let final_word = trouble == Trouble::WrongVersion && self.route != Route::Cuda;
        let next = self
            .setup
            .as_ref()
            .and_then(|setup| self.route.after_failure(setup.model()))
            .filter(|_| !final_word);
        let Some(route) = next else {
            return self.give_up(trouble, effects);
        };
        let reason = match failed {
            Failed::Start => Reason::StartFailed(self.route),
            Failed::WarmUp => Reason::WarmUpFailed(self.route),
        };
        self.reason = Some(reason);
        effects.push(Effect::Recovered {
            trouble,
            route,
            reason,
        });
        self.start(now, route, effects);
    }

    fn give_up(&mut self, trouble: Trouble, effects: &mut Vec<Effect>) {
        self.phase = Phase::Off;
        self.disappoint(&trouble, effects);
    }

    fn disappoint(&mut self, trouble: &Trouble, effects: &mut Vec<Effect>) {
        self.refuse(|_| true, trouble, effects);
        if let Some(demand) = self.demand.as_mut().filter(|demand| demand.pending) {
            demand.pending = false;
            self.outcome = match trouble {
                Trouble::Cancelled => Outcome::Cancelled,
                trouble => Outcome::Failed(trouble.clone()),
            };
            effects.push(Effect::Prepared(Err(trouble.clone())));
        }
    }

    fn release(&mut self, now: Time, trouble: Trouble, effects: &mut Vec<Effect>) {
        if self.is_preparing() {
            effects.push(Effect::Prepared(Err(trouble.clone())));
        }
        self.demand = None;
        self.outcome = Outcome::None;
        self.cuda_broke = None;
        self.refuse(|_| true, &trouble, effects);
        self.abandon(now, &trouble, effects);
    }

    fn abandon(&mut self, now: Time, trouble: &Trouble, effects: &mut Vec<Effect>) {
        match &mut self.phase {
            Phase::Off => {}
            Phase::Getting(_) => {
                self.drop_work(*trouble == Trouble::Cancelled, effects);
            }
            Phase::Starting { .. } => self.kill(now, Next::Nothing, effects),
            Phase::Up => {
                self.fail_running(trouble, effects);
                self.kill(now, Next::Nothing, effects);
            }
            Phase::Stopping { next, .. } => *next = Next::Nothing,
        }
    }

    fn refuse(
        &mut self,
        which: impl Fn(&Job) -> bool,
        trouble: &Trouble,
        effects: &mut Vec<Effect>,
    ) {
        self.queue.retain(|job| {
            let refused = which(job);
            if refused {
                effects.push(Effect::Answer(job.id, Err(trouble.clone())));
            }
            !refused
        });
    }

    fn fail_running(&mut self, trouble: &Trouble, effects: &mut Vec<Effect>) {
        let running = self.slots.iter().filter_map(Slot::job);
        effects.extend(running.map(|job| Effect::Answer(job, Err(trouble.clone()))));
        self.empty_slots();
    }

    fn kill(&mut self, now: Time, next: Next, effects: &mut Vec<Effect>) {
        effects.push(Effect::Kill);
        self.empty_slots();
        self.leaving = None;
        self.phase = Phase::Stopping {
            until: Some(now.after(STOP_LIMIT_MS)),
            next,
        };
    }

    fn empty_slots(&mut self) {
        self.slots = std::array::from_fn(Slot::new);
        self.uses = 0;
    }

    fn distrust_cuda(&mut self) {
        if self.route == Route::Cuda {
            self.cuda_broke = self.setup.clone();
        }
    }
}
