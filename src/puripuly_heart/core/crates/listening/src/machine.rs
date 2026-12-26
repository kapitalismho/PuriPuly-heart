use std::sync::Arc;

use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_models::Package;
use puripuly_recognition::Stop;
use puripuly_speech::Settings;

use crate::plan::{Plan, Source};
use crate::state::{Phase, Reason, State, Trouble, Waiting};

pub const READY_WITHIN_MS: u64 = 35 * 60_000;
pub const OPENED_WITHIN_MS: u64 = 45_000;
pub const ENDED_WITHIN_MS: u64 = 5_000;

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Switch(bool),
    Retry,
    Planned(Arc<Plan>),
    Obtained(Result<(), Arc<Failure>>),
    Opened(Result<(), Arc<Failure>>),
    Service {
        number: u64,
        standing: Standing,
        failure: Option<Arc<Failure>>,
    },
    EarEnded(Option<Arc<Failure>>),
    Close,
    Tick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Standing {
    Waiting,
    Ready,
    GivenUp,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Obtain(Vec<Package>),
    LeaveModels,
    Serve { number: u64, plan: Arc<Plan> },
    Release(Stop),
    Open(Source),
    LeaveSound,
    Listen { settings: Settings, plan: Arc<Plan> },
    Change(Settings),
    StopEar,
    LeaveEar,
    Report(Trouble),
    Alert(Arc<Failure>),
}

#[derive(Clone, Debug, PartialEq)]
enum Models {
    Unknown,
    Asked(Vec<Package>),
    Here(Vec<Package>),
}

#[derive(Clone, Debug, PartialEq)]
struct Line {
    number: u64,
    plan: Arc<Plan>,
    ready: bool,
    proven: bool,
    until: Time,
}

#[derive(Clone, Debug, PartialEq)]
enum Sound {
    None,
    Opening { source: Source, until: Time },
    Held(Source),
}

#[derive(Clone, Debug, PartialEq)]
enum Ear {
    None,
    Hearing { source: Source, settings: Settings },
    Ending { until: Time },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Machine {
    channel: Channel,
    wanted: bool,
    plan: Option<Arc<Plan>>,
    failed: Option<Trouble>,
    refused: Option<(Arc<Plan>, Trouble)>,
    outage: Option<Trouble>,
    models: Models,
    repaired: bool,
    line: Option<Line>,
    leaving: bool,
    earlier: Option<Arc<Plan>>,
    sound: Sound,
    ear: Ear,
    served: u64,
    effects: Vec<Effect>,
}

impl Machine {
    pub fn new(channel: Channel) -> Self {
        Self {
            channel,
            wanted: false,
            plan: None,
            failed: None,
            refused: None,
            outage: None,
            models: Models::Unknown,
            repaired: false,
            line: None,
            leaving: false,
            earlier: None,
            sound: Sound::None,
            ear: Ear::None,
            served: 0,
            effects: Vec::new(),
        }
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        match event {
            Event::Switch(on) => self.switch(on),
            Event::Retry => {
                if self.wanted {
                    self.failed = None;
                }
            }
            Event::Planned(plan) => self.planned(plan),
            Event::Obtained(result) => self.obtained(result),
            Event::Opened(result) => self.opened(result),
            Event::Service {
                number,
                standing,
                failure,
            } => {
                if self.line.as_ref().is_some_and(|line| line.number == number) {
                    self.service(now, standing, failure);
                }
            }
            Event::EarEnded(failure) => {
                let expected = matches!(self.ear, Ear::Ending { .. });
                self.ear = Ear::None;
                if !expected {
                    let failure = failure.unwrap_or_else(|| {
                        self.failure("source_failure", FailureCategory::Unavailable)
                    });
                    self.fail(Reason::of_sound(&failure, Reason::SourceLost), failure);
                }
            }
            Event::Close => self.switch(false),
            Event::Tick => {}
        }
        self.pass_time(now);
        self.advance(now);
        std::mem::take(&mut self.effects)
    }

    pub fn next_wake(&self) -> Option<Time> {
        let line = self
            .line
            .as_ref()
            .filter(|line| !line.ready)
            .map(|line| line.until);
        let sound = match &self.sound {
            Sound::Opening { until, .. } => Some(*until),
            _ => None,
        };
        let ear = match &self.ear {
            Ear::Ending { until } => Some(*until),
            _ => None,
        };
        [line, sound, ear].into_iter().flatten().min()
    }

    pub fn state(&self) -> State {
        let line = self.line.as_ref();
        let ready = line.filter(|line| line.ready).map(|line| &line.plan);
        State {
            wanted: self.wanted,
            phase: self.phase(),
            provider: line.map(|line| line.plan.hearer.provider().into()),
            trouble: self
                .failed
                .as_ref()
                .or(self.refused.as_ref().map(|(_, trouble)| trouble))
                .or(self.outage.as_ref())
                .cloned(),
            serving: self.earlier.as_ref().or(ready).cloned(),
            refused: self
                .refused
                .as_ref()
                .filter(|_| line.is_some())
                .map(|(plan, _)| plan.clone()),
            voices: Vec::new(),
        }
    }

    pub fn changing(&self) -> bool {
        self.earlier.is_some()
    }

    pub fn goes_on_with(&self, plan: &Plan) -> bool {
        self.plan
            .as_ref()
            .is_some_and(|known| known.heard_alike(plan) && known.source == plan.source)
    }

    fn phase(&self) -> Phase {
        if !self.trying() {
            return match (&self.ear, &self.failed) {
                (Ear::None, None) => Phase::Off,
                (Ear::None, Some(_)) => Phase::Failed,
                _ => Phase::Stopping,
            };
        }
        let served = self
            .line
            .as_ref()
            .map(|line| line.ready || self.earlier.is_some());
        match served {
            None => Phase::Starting(Waiting::Model),
            Some(false) => Phase::Starting(Waiting::Recognition),
            Some(true) if matches!(self.ear, Ear::Hearing { .. }) => Phase::On,
            Some(true) => Phase::Starting(Waiting::Sound),
        }
    }

    fn trying(&self) -> bool {
        self.wanted && self.failed.is_none()
    }

    fn switch(&mut self, on: bool) {
        if !on || !self.trying() {
            self.failed = None;
            self.repaired = false;
        }
        self.wanted = on;
    }

    fn planned(&mut self, plan: Arc<Plan>) {
        let known = self.plan.replace(plan.clone());
        if known.as_ref().is_some_and(|known| known.same_as(&plan)) {
            self.plan = known;
            return;
        }
        let keyless = |known: &Arc<Plan>| plan.keys.is_err() && known.heard_alike(&plan);
        if known.as_ref().is_some_and(keyless) {
            if let Some((refused, _)) = &mut self.refused {
                *refused = plan;
            }
            return;
        }
        self.refused = None;
        self.repaired = false;
        let failed = self.failed.take().is_some();
        if failed
            && !self.wanted
            && self.channel == Channel::Own
            && let Err(failure) = &plan.keys
        {
            self.failed = Some(Trouble {
                reason: Reason::ProviderFailed,
                failure: failure.clone(),
            });
        }
    }

    fn obtained(&mut self, result: Result<(), Arc<Failure>>) {
        let Models::Asked(packages) = std::mem::replace(&mut self.models, Models::Unknown) else {
            return;
        };
        match result {
            Ok(()) => self.models = Models::Here(packages),
            Err(failure) => {
                let needs = |plan: &Arc<Plan>| plan.hearer.packages() == packages;
                if self.plan.as_ref().is_some_and(needs) {
                    self.decline(Reason::AdmissionRejected, failure);
                }
            }
        }
    }

    fn opened(&mut self, result: Result<(), Arc<Failure>>) {
        let Sound::Opening { source, .. } = std::mem::replace(&mut self.sound, Sound::None) else {
            return;
        };
        match result {
            Ok(()) => self.sound = Sound::Held(source),
            Err(failure) => self.fail(
                Reason::of_sound(&failure, Reason::SourceOpenFailed),
                failure,
            ),
        }
    }

    fn service(&mut self, now: Time, standing: Standing, failure: Option<Arc<Failure>>) {
        let Some(line) = &mut self.line else {
            return;
        };
        if standing != Standing::GivenUp {
            if standing == Standing::Ready {
                (line.ready, line.proven) = (true, true);
                self.earlier = None;
            }
            self.outage = failure.map(|failure| Trouble {
                reason: Reason::ProviderFailed,
                failure,
            });
            return;
        }
        let failure =
            failure.unwrap_or_else(|| self.failure("provider_failed", FailureCategory::Provider));
        self.given_up(now, failure);
    }

    fn given_up(&mut self, now: Time, failure: Arc<Failure>) {
        if let Some(earlier) = self.earlier.take() {
            let gave_up = |line: &Line| {
                self.plan
                    .as_ref()
                    .is_some_and(|plan| line.plan.heard_alike(plan))
            };
            if self.line.as_ref().is_some_and(gave_up) {
                self.decline(Reason::ProviderFailed, failure);
            }
            self.serve(now, earlier, true);
            return;
        }
        let damaged = matches!(failure.code.as_str(), "model_missing" | "model_invalid");
        let needs_files = self
            .line
            .as_ref()
            .is_some_and(|line| !line.plan.hearer.packages().is_empty());
        if damaged && needs_files && !self.repaired {
            self.repaired = true;
            self.models = Models::Unknown;
            self.release(Stop::Now);
            return;
        }
        let talked = self.channel == Channel::Own && self.phase() == Phase::On;
        self.fail(Reason::ProviderFailed, failure.clone());
        if talked {
            self.effects.push(Effect::Alert(failure));
        }
    }

    fn decline(&mut self, reason: Reason, failure: Arc<Failure>) {
        if self.line.is_none() {
            self.fail(reason, failure);
            return;
        }
        let trouble = Trouble { reason, failure };
        self.effects.push(Effect::Report(trouble.clone()));
        self.refused = self.plan.clone().map(|plan| (plan, trouble));
    }

    fn fail(&mut self, reason: Reason, failure: Arc<Failure>) {
        let trouble = Trouble { reason, failure };
        self.effects.push(Effect::Report(trouble.clone()));
        self.failed = Some(trouble);
        if self.channel == Channel::Own || reason == Reason::AdmissionRejected {
            self.wanted = false;
        }
    }

    fn failure(&self, code: &str, category: FailureCategory) -> Arc<Failure> {
        let channel = match self.channel {
            Channel::Own => "self",
            Channel::Peer => "peer",
        };
        let code = format!("capture.{channel}.{code}");
        Arc::new(Failure::new("capture", "lifecycle", &code, category))
    }

    fn pass_time(&mut self, now: Time) {
        let late = |line: &Line| !line.ready && line.until <= now;
        if self.line.as_ref().is_some_and(late) {
            let failure = self.failure("readiness_timeout", FailureCategory::Timeout);
            self.given_up(now, failure);
        }
        if matches!(self.sound, Sound::Opening { until, .. } if until <= now) {
            let failure = self.failure("source_open_timeout", FailureCategory::Timeout);
            self.fail(Reason::SourceOpenFailed, failure);
        }
        if matches!(self.ear, Ear::Ending { until } if until <= now) {
            self.ear = Ear::None;
            self.effects.push(Effect::LeaveEar);
            let failure = self.failure("cleanup_failed", FailureCategory::Timeout);
            self.effects.push(Effect::Report(Trouble {
                reason: Reason::CleanupFailed,
                failure,
            }));
        }
    }

    fn advance(&mut self, now: Time) {
        self.let_go();
        if self.trying()
            && let Some(plan) = self.plan.clone()
        {
            let refused = |(refused, _): &(Arc<Plan>, Trouble)| *refused == plan;
            if self.line.is_none() || !self.refused.as_ref().is_some_and(refused) {
                self.provide(now, &plan);
            }
            if self.trying() {
                self.hear(now, &plan);
            }
        }
        if !self.trying() {
            self.wind_down(now);
        }
    }

    fn provide(&mut self, now: Time, plan: &Arc<Plan>) {
        if matches!(&self.line, Some(line) if line.plan.heard_alike(plan)) {
            return;
        }
        if let Some(failure) = plan.hearer.defect(self.channel) {
            self.fail(Reason::AdmissionRejected, Arc::new(failure));
            return;
        }
        if let Err(failure) = &plan.keys {
            self.decline(Reason::ProviderFailed, failure.clone());
            return;
        }
        let packages = plan.hearer.packages();
        let here = matches!(&self.models, Models::Here(known) if *known == packages);
        if !packages.is_empty() && !here {
            if !matches!(&self.models, Models::Asked(asked) if *asked == packages) {
                self.leave_models();
                self.models = Models::Asked(packages.clone());
                self.effects.push(Effect::Obtain(packages));
            }
            return;
        }
        match &self.line {
            Some(line) if line.plan.hearer.recognizes() && plan.hearer.recognizes() => {
                if line.proven {
                    self.earlier = Some(line.plan.clone());
                }
                self.serve(now, plan.clone(), false);
            }
            line => {
                let served = line.is_some();
                self.stop_ear(now);
                if self.ear == Ear::None {
                    if served {
                        self.release(Stop::WhenFinished);
                    }
                    self.serve(now, plan.clone(), false);
                }
            }
        }
    }

    fn serve(&mut self, now: Time, plan: Arc<Plan>, proven: bool) {
        self.served += 1;
        self.outage = None;
        let ready = !plan.hearer.loads();
        if ready {
            self.earlier = None;
        }
        self.line = Some(Line {
            number: self.served,
            plan: plan.clone(),
            ready,
            proven: proven || ready,
            until: now.after(READY_WITHIN_MS),
        });
        self.effects.push(Effect::Serve {
            number: self.served,
            plan,
        });
    }

    fn hear(&mut self, now: Time, plan: &Arc<Plan>) {
        let Some(line) = &self.line else {
            self.stop_ear(now);
            self.leave_sound();
            return;
        };
        let served = if line.plan.heard_alike(plan) {
            plan
        } else {
            &line.plan
        };
        let settings = served.ear;
        let hearer = line.plan.clone();
        match &self.ear {
            Ear::Ending { .. } => {}
            Ear::Hearing { source, .. } if *source != plan.source => {
                if self.sound == Sound::Held(plan.source.clone()) {
                    self.stop_ear(now);
                } else {
                    self.open(now, &plan.source);
                }
            }
            Ear::Hearing {
                source,
                settings: known,
            } => {
                if *known != settings {
                    self.effects.push(Effect::Change(settings));
                    self.ear = Ear::Hearing {
                        source: source.clone(),
                        settings,
                    };
                }
                self.leave_sound();
            }
            Ear::None => {
                let early = self.channel == Channel::Peer;
                if !early && !line.ready && self.earlier.is_none() {
                    self.leave_sound();
                } else if self.sound == Sound::Held(plan.source.clone()) {
                    self.sound = Sound::None;
                    self.ear = Ear::Hearing {
                        source: plan.source.clone(),
                        settings,
                    };
                    self.effects.push(Effect::Listen {
                        settings,
                        plan: hearer,
                    });
                } else {
                    self.open(now, &plan.source);
                }
            }
        }
    }

    fn wind_down(&mut self, now: Time) {
        self.leave_models();
        self.leave_sound();
        self.refused = None;
        self.stop_ear(now);
        if self.failed.is_none() {
            if self.line.is_some() || self.leaving {
                self.release(Stop::Now);
            }
        } else if self.line.take().is_some() {
            self.leaving = true;
            self.let_go();
        }
    }

    fn let_go(&mut self) {
        if self.leaving && self.ear == Ear::None {
            self.release(Stop::WhenFinished);
        }
    }

    fn open(&mut self, now: Time, source: &Source) {
        if matches!(&self.sound, Sound::Opening { source: known, .. } if known == source) {
            return;
        }
        self.leave_sound();
        self.sound = Sound::Opening {
            source: source.clone(),
            until: now.after(OPENED_WITHIN_MS),
        };
        self.effects.push(Effect::Open(source.clone()));
    }

    fn stop_ear(&mut self, now: Time) {
        if matches!(self.ear, Ear::Hearing { .. }) {
            self.ear = Ear::Ending {
                until: now.after(ENDED_WITHIN_MS),
            };
            self.effects.push(Effect::StopEar);
        }
    }

    fn release(&mut self, stop: Stop) {
        self.line = None;
        self.leaving = false;
        self.earlier = None;
        self.outage = None;
        self.effects.push(Effect::Release(stop));
    }

    fn leave_models(&mut self) {
        if matches!(self.models, Models::Asked(_)) {
            self.effects.push(Effect::LeaveModels);
        }
        self.models = Models::Unknown;
    }

    fn leave_sound(&mut self) {
        if std::mem::replace(&mut self.sound, Sound::None) != Sound::None {
            self.effects.push(Effect::LeaveSound);
        }
    }
}
