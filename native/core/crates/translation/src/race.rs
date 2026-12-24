use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::Poll;
use std::time::Duration;

use puripuly_base::{Failure, FailureCategory, Time};
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::Instant;

use crate::translator::{Disposition, Reporter};

pub const SECOND_REQUEST_AFTER: u64 = 1_300;
pub const OTHER_ROUTE_AFTER: u64 = 4_000;
pub const LAST_RESORT_AFTER: u64 = 4_400;
pub const OTHER_ROUTE_STAYS: u64 = 3_600_000;
pub const FIRST_ROUTE_TRIAL: u64 = 1_300;
pub const LOSER_GRACE: u64 = 50;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Plan {
    routes: &'static [&'static [Step]],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Step {
    endpoint: usize,
    after: After,
    on_first_error: bool,
    on_retryable_error_of: &'static [usize],
    moves_to: Option<usize>,
    despite_refusal: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum After {
    Failure,
    Request(u64),
    Step { index: usize, delay: u64 },
}

const fn first(endpoint: usize) -> Step {
    Step {
        endpoint,
        after: After::Request(0),
        on_first_error: false,
        on_retryable_error_of: &[],
        moves_to: None,
        despite_refusal: true,
    }
}

const fn again(endpoint: usize) -> Step {
    Step {
        after: After::Request(SECOND_REQUEST_AFTER),
        on_first_error: true,
        ..first(endpoint)
    }
}

const fn other_route(
    endpoint: usize,
    after: After,
    errors_of: &'static [usize],
    route: usize,
) -> Step {
    Step {
        after,
        on_retryable_error_of: errors_of,
        moves_to: Some(route),
        despite_refusal: false,
        ..first(endpoint)
    }
}

pub const SINGLE: Plan = Plan {
    routes: &[&[first(0)]],
};
pub const HEDGED: Plan = Plan {
    routes: &[&[first(0), again(0)]],
};
pub const TOGETHER: Plan = Plan {
    routes: &[&[first(0), first(0)]],
};
pub const IN_TURN: Plan = Plan {
    routes: &[&[
        first(0),
        Step {
            after: After::Failure,
            ..again(0)
        },
    ]],
};
pub const PATIENT: Plan = Plan {
    routes: &[&[
        first(0),
        Step {
            on_first_error: false,
            ..again(0)
        },
    ]],
};
pub const HEDGED_WITH_LAST_RESORT: Plan = Plan {
    routes: &[&[
        first(0),
        again(0),
        Step {
            after: After::Request(LAST_RESORT_AFTER),
            ..first(1)
        },
    ]],
};
pub const TWO_ROUTES: Plan = Plan {
    routes: &[
        &[
            first(0),
            again(1),
            other_route(2, After::Request(OTHER_ROUTE_AFTER), &[0, 1], 1),
        ],
        &[first(2), again(2)],
    ],
};
pub const THREE_ROUTES: Plan = Plan {
    routes: &[
        &[
            first(0),
            again(0),
            other_route(1, After::Request(OTHER_ROUTE_AFTER), &[0, 1], 1),
            other_route(
                2,
                After::Step {
                    index: 2,
                    delay: SECOND_REQUEST_AFTER,
                },
                &[2],
                2,
            ),
        ],
        &[
            first(1),
            again(1),
            other_route(2, After::Request(OTHER_ROUTE_AFTER), &[0, 1], 2),
        ],
        &[first(2), again(2)],
    ],
};

impl Plan {
    pub fn races(self) -> bool {
        self.routes[0].len() > 1
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Routes {
    plan: Plan,
    current: usize,
    try_earlier_at: Option<Time>,
}

impl Routes {
    pub fn new(plan: Plan) -> Self {
        Self {
            plan,
            current: 0,
            try_earlier_at: None,
        }
    }

    pub fn current(&self) -> usize {
        self.current
    }

    pub fn earlier_route_due(&self) -> Option<Time> {
        self.try_earlier_at
    }

    pub fn begin(&mut self, now: Time) -> (Race, Vec<Effect>) {
        let trial = self.try_earlier_at.is_some_and(|at| now >= at).then(|| {
            self.try_earlier_at = Some(now.after(OTHER_ROUTE_STAYS));
            self.current - 1
        });
        Race::start(self.plan, self.current, trial, now)
    }

    pub fn moved_to(&mut self, now: Time, route: usize) {
        if route > self.current {
            log::info!("[LLM] route switched active={}->{route}", self.current);
            self.current = route;
            self.try_earlier_at = Some(now.after(OTHER_ROUTE_STAYS));
        }
    }

    pub fn trial_ended(&mut self, now: Time, route: usize, answered: bool) {
        if answered && route + 1 == self.current {
            log::info!(
                "[LLM] route trial restored active={}->{route}",
                self.current
            );
            self.current = route;
        }
        self.try_earlier_at = (self.current > 0).then(|| now.after(OTHER_ROUTE_STAYS));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Runner {
    Trial,
    Step(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Event {
    Answered(Runner),
    Failed { runner: Runner, retryable: bool },
    Tick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Effect {
    Start { runner: Runner, endpoint: usize },
    Stop(Runner),
    MovedTo(usize),
    TrialEnded { route: usize, answered: bool },
    Won(Runner),
    Lost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Progress {
    Waiting,
    Running { since: Time },
    Answered,
    Failed { retryable: bool },
    Dropped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Verdict {
    Open,
    Won { losers_until: Time },
    Lost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Trial {
    route: usize,
    until: Time,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Race {
    steps: &'static [Step],
    progress: Vec<Progress>,
    trial: Option<Trial>,
    started: Time,
    refused: bool,
    verdict: Verdict,
}

impl Race {
    fn start(plan: Plan, route: usize, trial: Option<usize>, now: Time) -> (Self, Vec<Effect>) {
        let steps = plan.routes[route];
        let mut progress = vec![Progress::Waiting; steps.len()];
        progress[0] = Progress::Running { since: now };
        let mut effects = Vec::with_capacity(2);
        if let Some(route) = trial {
            effects.push(Effect::Start {
                runner: Runner::Trial,
                endpoint: plan.routes[route][0].endpoint,
            });
        }
        effects.push(Effect::Start {
            runner: Runner::Step(0),
            endpoint: steps[0].endpoint,
        });
        let trial = trial.map(|route| Trial {
            route,
            until: now.after(FIRST_ROUTE_TRIAL),
        });
        let race = Self {
            steps,
            progress,
            trial,
            started: now,
            refused: false,
            verdict: Verdict::Open,
        };
        (race, effects)
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Answered(runner) => {
                match runner {
                    Runner::Trial => self.end_trial(true, &mut effects),
                    Runner::Step(index) => self.progress[index] = Progress::Answered,
                }
                if self.verdict == Verdict::Open {
                    self.verdict = Verdict::Won {
                        losers_until: now.after(LOSER_GRACE),
                    };
                    self.drop_steps(|progress| progress == Progress::Waiting);
                    effects.push(Effect::Won(runner));
                }
            }
            Event::Failed {
                runner: Runner::Trial,
                ..
            } => self.end_trial(false, &mut effects),
            Event::Failed {
                runner: Runner::Step(index),
                retryable,
            } => {
                self.progress[index] = Progress::Failed { retryable };
                self.refused |= !retryable;
            }
            Event::Tick => {}
        }
        if self.trial.is_some_and(|trial| now >= trial.until) {
            effects.push(Effect::Stop(Runner::Trial));
            self.end_trial(false, &mut effects);
        }
        match self.verdict {
            Verdict::Open => self.advance(now, &mut effects),
            Verdict::Won { losers_until } if now >= losers_until => {
                let losers =
                    self.drop_steps(|progress| matches!(progress, Progress::Running { .. }));
                effects.extend(losers.into_iter().map(Effect::Stop));
            }
            Verdict::Won { .. } | Verdict::Lost => {}
        }
        effects
    }

    pub fn next_wake(&self) -> Option<Time> {
        let trial = self.trial.map(|trial| trial.until);
        let steps = match self.verdict {
            Verdict::Open => (0..self.steps.len())
                .filter(|&index| self.progress[index] == Progress::Waiting)
                .filter_map(|index| self.due(index))
                .min(),
            Verdict::Won { losers_until } => self.running().then_some(losers_until),
            Verdict::Lost => None,
        };
        [trial, steps].into_iter().flatten().min()
    }

    fn is_won(&self) -> bool {
        matches!(self.verdict, Verdict::Won { .. })
    }

    pub fn is_over(&self) -> bool {
        self.verdict != Verdict::Open && self.trial.is_none() && !self.running()
    }

    pub fn abandon(&mut self) -> Vec<Effect> {
        let mut effects = Vec::new();
        if self.trial.is_some() {
            effects.push(Effect::Stop(Runner::Trial));
            self.end_trial(false, &mut effects);
        }
        let stopped = self.drop_steps(|progress| matches!(progress, Progress::Running { .. }));
        effects.extend(stopped.into_iter().map(Effect::Stop));
        self.drop_steps(|progress| progress == Progress::Waiting);
        self.verdict = Verdict::Lost;
        effects
    }

    fn running(&self) -> bool {
        self.progress
            .iter()
            .any(|progress| matches!(progress, Progress::Running { .. }))
    }

    fn end_trial(&mut self, answered: bool, effects: &mut Vec<Effect>) {
        if let Some(trial) = self.trial.take() {
            effects.push(Effect::TrialEnded {
                route: trial.route,
                answered,
            });
        }
    }

    fn drop_steps(&mut self, which: impl Fn(Progress) -> bool) -> Vec<Runner> {
        let mut dropped = Vec::new();
        for (index, progress) in self.progress.iter_mut().enumerate() {
            if which(*progress) {
                *progress = Progress::Dropped;
                dropped.push(Runner::Step(index));
            }
        }
        dropped
    }

    fn due(&self, index: usize) -> Option<Time> {
        match self.steps[index].after {
            After::Failure => None,
            After::Request(delay) => Some(self.started.after(delay)),
            After::Step { index, delay } => match self.progress[index] {
                Progress::Running { since } => Some(since.after(delay)),
                _ => None,
            },
        }
    }

    fn advance(&mut self, now: Time, effects: &mut Vec<Effect>) {
        for (index, step) in self.steps.iter().enumerate() {
            if self.progress[index] != Progress::Waiting {
                continue;
            }
            if self.refused && !step.despite_refusal {
                self.progress[index] = Progress::Dropped;
                continue;
            }
            let first_failed = matches!(self.progress[0], Progress::Failed { .. });
            let retryable = |of: &usize| self.progress[*of] == Progress::Failed { retryable: true };
            if step.on_first_error && first_failed
                || step.on_retryable_error_of.iter().any(retryable)
                || self.due(index).is_some_and(|at| now >= at)
            {
                self.progress[index] = Progress::Running { since: now };
                effects.push(Effect::Start {
                    runner: Runner::Step(index),
                    endpoint: step.endpoint,
                });
                effects.extend(step.moves_to.map(Effect::MovedTo));
            }
        }
        let waiting = self.progress.contains(&Progress::Waiting);
        if !waiting && !self.running() && self.trial.is_none() {
            self.verdict = Verdict::Lost;
            effects.push(Effect::Lost);
        }
    }
}

pub(crate) enum Outcome {
    Won {
        text: String,
        attempts: usize,
    },
    Lost {
        failures: Vec<Failure>,
        attempts: usize,
    },
}

impl Outcome {
    pub(crate) fn attempts(&self) -> usize {
        match self {
            Self::Won { attempts, .. } | Self::Lost { attempts, .. } => *attempts,
        }
    }
}

type Running = (
    Runner,
    Pin<Box<dyn Future<Output = Result<String, Failure>> + Send>>,
);

pub(crate) struct RouteOwner {
    routes: Mutex<Routes>,
    origin: Instant,
}

impl RouteOwner {
    pub(crate) fn new(plan: Plan) -> Self {
        Self {
            routes: Mutex::new(Routes::new(plan)),
            origin: Instant::now(),
        }
    }

    fn now(&self) -> Time {
        Time(self.origin.elapsed().as_millis() as u64)
    }

    pub(crate) fn change<T>(&self, change: impl FnOnce(&mut Routes, Time) -> T) -> T {
        let mut routes = self.routes.lock().unwrap_or_else(PoisonError::into_inner);
        change(&mut routes, self.now())
    }
}

pub(crate) struct Racing<Attempt> {
    race: Race,
    owner: Arc<RouteOwner>,
    attempt: Attempt,
    running: Vec<Running>,
    report: Reporter,
    failures: Vec<(Runner, Failure)>,
    trial_timed_out: bool,
    attempts: usize,
    answer: Option<String>,
    outcome: Option<Outcome>,
    _permit: OwnedSemaphorePermit,
}

impl<Attempt, Answering> Racing<Attempt>
where
    Attempt: Fn(usize) -> Answering + Send + 'static,
    Answering: Future<Output = Result<String, Failure>> + Send + 'static,
{
    pub(crate) fn start(
        owner: Arc<RouteOwner>,
        permit: OwnedSemaphorePermit,
        report: Reporter,
        attempt: Attempt,
    ) -> Self {
        let (race, effects) = owner.change(Routes::begin);
        let mut racing = Self {
            race,
            owner,
            attempt,
            running: Vec::new(),
            report,
            failures: Vec::new(),
            trial_timed_out: false,
            attempts: 0,
            answer: None,
            outcome: None,
            _permit: permit,
        };
        racing.carry_out(effects);
        racing
    }

    pub(crate) async fn finish(mut self) -> Outcome {
        loop {
            if let Some(outcome) = self.outcome.take() {
                if !self.race.is_over() {
                    tokio::spawn(async move { self.wind_down().await });
                }
                return outcome;
            }
            self.step().await;
        }
    }

    async fn wind_down(&mut self) {
        while !self.race.is_over() {
            self.step().await;
        }
    }

    async fn step(&mut self) {
        let wake = self
            .race
            .next_wake()
            .map(|at| self.owner.origin + Duration::from_millis(at.0));
        let running = &mut self.running;
        let ended = std::future::poll_fn(|context| {
            for index in 0..running.len() {
                if let Poll::Ready(result) = running[index].1.as_mut().poll(context) {
                    return Poll::Ready((running.remove(index).0, result));
                }
            }
            Poll::Pending
        });
        let event = match wake {
            Some(wake) => tokio::select! {
                biased;
                ended = ended => Some(ended),
                () = tokio::time::sleep_until(wake) => None,
            },
            None => Some(ended.await),
        };
        let event = match event {
            None => Event::Tick,
            Some((runner, Ok(text))) => {
                self.answer = Some(text);
                Event::Answered(runner)
            }
            Some((runner, Err(failure))) => {
                let retryable = crate::failure::retryable(&failure);
                self.failures.push((runner, failure));
                Event::Failed { runner, retryable }
            }
        };
        let effects = self.race.on_event(self.owner.now(), event);
        self.carry_out(effects);
        if self.race.is_won() {
            report_all(&self.report, &mut self.failures, Disposition::Recovered);
        }
    }

    fn carry_out(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            match effect {
                Effect::Start { runner, endpoint } => {
                    self.attempts += 1;
                    self.running
                        .push((runner, Box::pin((self.attempt)(endpoint))));
                }
                Effect::Stop(runner) => {
                    self.running.retain(|(running, _)| *running != runner);
                    self.trial_timed_out |= runner == Runner::Trial;
                }
                Effect::MovedTo(route) => {
                    self.owner.change(|routes, now| routes.moved_to(now, route))
                }
                Effect::TrialEnded { route, answered } => {
                    self.owner
                        .change(|routes, now| routes.trial_ended(now, route, answered));
                }
                Effect::Won(_) => {
                    let text = self.answer.take().unwrap_or_default();
                    self.outcome = Some(Outcome::Won {
                        text,
                        attempts: self.attempts,
                    });
                }
                Effect::Lost => {
                    if self.trial_timed_out {
                        self.failures.push((Runner::Trial, trial_timeout()));
                    }
                    self.outcome = Some(Outcome::Lost {
                        failures: in_order(&mut self.failures).collect(),
                        attempts: self.attempts,
                    });
                }
            }
        }
    }
}

fn in_order(failures: &mut Vec<(Runner, Failure)>) -> impl Iterator<Item = Failure> {
    failures.sort_by_key(|(runner, _)| *runner);
    failures.drain(..).map(|(_, failure)| failure)
}

fn report_all(report: &Reporter, failures: &mut Vec<(Runner, Failure)>, disposition: Disposition) {
    for failure in in_order(failures) {
        report(failure, disposition);
    }
}

impl<Attempt> Drop for Racing<Attempt> {
    fn drop(&mut self) {
        report_all(&self.report, &mut self.failures, Disposition::Degraded);
        for effect in self.race.abandon() {
            if let Effect::TrialEnded { route, answered } = effect {
                self.owner
                    .change(|routes, now| routes.trial_ended(now, route, answered));
            }
        }
    }
}

fn trial_timeout() -> Failure {
    Failure::new(
        "provider.llm",
        "translate",
        "provider.timeout",
        FailureCategory::Timeout,
    )
    .with("provider", "llm")
    .with("reason", "route_trial")
}
