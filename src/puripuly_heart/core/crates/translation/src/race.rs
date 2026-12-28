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
pub const SMALL_INDEX_AFTER: u64 = 2_000;
pub const SMALL_INDEX_STAYS: u64 = 600_000;
pub const LARGE_INDEX_PREFERRED: u64 = 800;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Plan {
    routes: &'static [&'static [Step]],
    trial_window: u64,
    preferred_for: u64,
    other_route_stays: u64,
    stays_after_failures: u32,
    confirms_routes: bool,
}

const fn over(routes: &'static [&'static [Step]]) -> Plan {
    Plan {
        routes,
        trial_window: FIRST_ROUTE_TRIAL,
        preferred_for: 0,
        other_route_stays: OTHER_ROUTE_STAYS,
        stays_after_failures: 1,
        confirms_routes: false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Step {
    endpoint: usize,
    after: After,
    on_first_error: bool,
    on_retryable_error_of: &'static [usize],
    moves_to: Option<usize>,
    despite_refusal: bool,
    repeats_trial: bool,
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
        repeats_trial: false,
    }
}

const fn again(endpoint: usize) -> Step {
    Step {
        after: After::Request(SECOND_REQUEST_AFTER),
        on_first_error: true,
        ..first(endpoint)
    }
}

const fn patiently(endpoint: usize) -> Step {
    Step {
        on_first_error: false,
        ..again(endpoint)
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

const fn first_route_again(after: u64) -> Step {
    Step {
        after: After::Request(after),
        on_first_error: true,
        repeats_trial: true,
        ..first(0)
    }
}

pub const SINGLE: Plan = over(&[&[first(0)]]);
pub const HEDGED: Plan = over(&[&[first(0), again(0)]]);
pub const TOGETHER: Plan = over(&[&[first(0), first(0)]]);
pub const IN_TURN: Plan = over(&[&[
    first(0),
    Step {
        after: After::Failure,
        ..again(0)
    },
]]);
pub const PATIENT: Plan = over(&[&[first(0), patiently(0)]]);
pub const HEDGED_WITH_LAST_RESORT: Plan = over(&[&[
    first(0),
    again(0),
    Step {
        after: After::Request(LAST_RESORT_AFTER),
        ..first(1)
    },
]]);
pub const TWO_ROUTES: Plan = over(&[
    &[
        first(0),
        again(1),
        other_route(2, After::Request(OTHER_ROUTE_AFTER), &[0, 1], 1),
    ],
    &[first(2), again(2)],
]);
pub const THREE_ROUTES: Plan = over(&[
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
]);
pub const LARGE_THEN_SMALL_INDEX: Plan = Plan {
    trial_window: SMALL_INDEX_AFTER,
    preferred_for: LARGE_INDEX_PREFERRED,
    other_route_stays: SMALL_INDEX_STAYS,
    stays_after_failures: 2,
    confirms_routes: true,
    ..over(&[
        &[
            first(0),
            patiently(0),
            other_route(1, After::Request(SMALL_INDEX_AFTER), &[0, 1], 1),
        ],
        &[first(1), patiently(1), first_route_again(SMALL_INDEX_AFTER)],
    ])
};

impl Plan {
    pub fn races(self) -> bool {
        self.routes[0].len() > 1
    }

    pub fn trial_window(self) -> u64 {
        self.trial_window
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Check(u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Asking {
    Nobody,
    Line,
    Check(Check),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Trialled {
    Answered,
    Failed,
    Left,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Routes {
    plan: Plan,
    current: usize,
    try_earlier_at: Option<Time>,
    failures: u32,
    confirmed_at: Option<Time>,
    other_route_answers: bool,
    asking: Asking,
    checks: u64,
}

impl Routes {
    pub fn new(plan: Plan) -> Self {
        Self {
            plan,
            current: 0,
            try_earlier_at: None,
            failures: 0,
            confirmed_at: None,
            other_route_answers: false,
            asking: Asking::Nobody,
            checks: 0,
        }
    }

    pub fn current(&self) -> usize {
        self.current
    }

    pub fn earlier_route_due(&self) -> Option<Time> {
        self.try_earlier_at
    }

    fn question_due(&self, now: Time) -> bool {
        match self.try_earlier_at {
            Some(at) => now >= at || self.plan.confirms_routes && !self.other_route_answers,
            None => {
                self.plan.confirms_routes
                    && self
                        .confirmed_at
                        .is_none_or(|at| now >= at.after(self.plan.other_route_stays))
            }
        }
    }

    pub fn begin(&mut self, now: Time) -> (Race, Vec<Effect>) {
        let trial = (self.asking != Asking::Line && self.question_due(now)).then(|| {
            self.asking = Asking::Line;
            self.current = self.current.max(1);
            self.try_earlier_at = Some(now.after(self.plan.other_route_stays));
            self.current - 1
        });
        Race::start(self.plan, self.current, trial, now)
    }

    pub fn begin_check(&mut self, now: Time) -> Option<Check> {
        let free = self.plan.confirms_routes && self.asking == Asking::Nobody;
        (free && self.question_due(now)).then(|| {
            self.checks += 1;
            let check = Check(self.checks);
            self.asking = Asking::Check(check);
            check
        })
    }

    pub fn check_ended(&mut self, now: Time, check: Check, answered: bool) {
        if self.asking != Asking::Check(check) {
            return;
        }
        self.asking = Asking::Nobody;
        if answered {
            self.first_route_confirmed(now);
        } else {
            self.current = self.current.max(1);
            self.failed(now);
        }
    }

    pub fn answered_as_usual(&mut self, now: Time) {
        self.confirmed_at = Some(now);
    }

    pub fn other_route_answered(&mut self, answered: bool) {
        self.other_route_answers = answered;
    }

    pub fn first_route_won(&mut self) {
        if self.current > 0 {
            self.other_route_answers = false;
        }
    }

    fn first_route_confirmed(&mut self, now: Time) {
        self.current = 0;
        self.failures = 0;
        self.try_earlier_at = None;
        self.confirmed_at = Some(now);
    }

    fn failed(&mut self, now: Time) {
        self.failures += 1;
        self.try_earlier_at = Some(if self.failures < self.plan.stays_after_failures {
            now
        } else {
            now.after(self.plan.other_route_stays)
        });
    }

    pub fn moved_to(&mut self, now: Time, route: usize) {
        if route > self.current {
            log::info!("[LLM] route switched active={}->{route}", self.current);
            self.current = route;
            self.failed(now);
        }
    }

    pub fn trial_ended(&mut self, now: Time, route: usize, how: Trialled) {
        self.asking = Asking::Nobody;
        match how {
            Trialled::Answered if route + 1 == self.current => {
                log::info!(
                    "[LLM] route trial restored active={}->{route}",
                    self.current
                );
                if route == 0 {
                    self.first_route_confirmed(now);
                } else {
                    self.current = route;
                    self.failures = 0;
                    self.try_earlier_at = Some(now.after(self.plan.other_route_stays));
                }
            }
            Trialled::Answered => {
                self.try_earlier_at = Some(now.after(self.plan.other_route_stays));
            }
            Trialled::Failed => self.failed(now),
            Trialled::Left => self.try_earlier_at = Some(now),
        }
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
    TrialEnded { route: usize, how: Trialled },
    AnsweredAsUsual,
    OtherRouteAnswered(bool),
    FirstRouteWon,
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
    preferred_until: Time,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Race {
    steps: &'static [Step],
    progress: Vec<Progress>,
    trial: Option<Trial>,
    tried: Option<Progress>,
    held: Option<Runner>,
    confirms: bool,
    on_first_route: bool,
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
        let tried = trial.map(|_| Progress::Running { since: now });
        let trial = trial.map(|route| Trial {
            route,
            until: now.after(plan.trial_window),
            preferred_until: now.after(plan.preferred_for),
        });
        let race = Self {
            steps,
            progress,
            trial,
            tried,
            held: None,
            confirms: plan.confirms_routes,
            on_first_route: route == 0,
            started: now,
            refused: false,
            verdict: Verdict::Open,
        };
        (race, effects)
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Answered(Runner::Trial) => {
                self.tried = Some(Progress::Answered);
                self.end_trial(Trialled::Answered, &mut effects);
                self.win(now, Runner::Trial, &mut effects);
            }
            Event::Answered(runner @ Runner::Step(index)) => {
                self.progress[index] = Progress::Answered;
                self.other_route_answered(runner, true, &mut effects);
                if self.confirms
                    && self.on_first_route
                    && self.verdict == Verdict::Open
                    && self.steps[index].moves_to.is_none()
                {
                    effects.push(Effect::AnsweredAsUsual);
                }
                self.held.get_or_insert(runner);
            }
            Event::Failed {
                runner: Runner::Trial,
                retryable,
            } => {
                self.tried = Some(Progress::Failed { retryable });
                self.end_trial(Trialled::Failed, &mut effects);
            }
            Event::Failed {
                runner: runner @ Runner::Step(index),
                retryable,
            } => {
                self.progress[index] = Progress::Failed { retryable };
                self.other_route_answered(runner, false, &mut effects);
                self.refused |= !retryable;
            }
            Event::Tick => {}
        }
        if self.trial.is_some_and(|trial| now >= trial.until) {
            if self.confirms && self.verdict == Verdict::Open {
                effects.push(Effect::OtherRouteAnswered(false));
            } else {
                self.stop_trial(&mut effects);
            }
            self.end_trial(Trialled::Failed, &mut effects);
        }
        if let Some(runner) = self.held
            && self.trial.is_none_or(|trial| now >= trial.preferred_until)
        {
            self.win(now, runner, &mut effects);
        }
        match self.verdict {
            Verdict::Open if self.held.is_some() => {}
            Verdict::Open => self.advance(now, &mut effects),
            Verdict::Won { losers_until } if now >= losers_until => {
                let losers =
                    self.drop_steps(|progress| matches!(progress, Progress::Running { .. }));
                effects.extend(losers.into_iter().map(Effect::Stop));
                if self.trial.is_none() {
                    self.stop_trial(&mut effects);
                }
            }
            Verdict::Won { .. } | Verdict::Lost => {}
        }
        effects
    }

    pub fn next_wake(&self) -> Option<Time> {
        let trial = self.trial.map(|trial| match self.verdict {
            Verdict::Open if self.held.is_some() => trial.until.min(trial.preferred_until),
            _ => trial.until,
        });
        let steps = match self.verdict {
            Verdict::Open if self.held.is_some() => None,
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
        self.stop_trial(&mut effects);
        self.end_trial(Trialled::Left, &mut effects);
        let stopped = self.drop_steps(|progress| matches!(progress, Progress::Running { .. }));
        effects.extend(stopped.into_iter().map(Effect::Stop));
        self.drop_steps(|progress| progress == Progress::Waiting);
        self.verdict = Verdict::Lost;
        effects
    }

    fn running(&self) -> bool {
        let late_trial = self.tried.filter(|_| self.trial.is_none());
        self.progress
            .iter()
            .chain(&late_trial)
            .any(|progress| matches!(progress, Progress::Running { .. }))
    }

    fn asks_first_route(&self, runner: Runner) -> bool {
        match runner {
            Runner::Trial => true,
            Runner::Step(index) => self.steps[index].endpoint == 0,
        }
    }

    fn other_route_answered(&self, runner: Runner, answered: bool, effects: &mut Vec<Effect>) {
        if self.confirms && self.verdict == Verdict::Open && !self.asks_first_route(runner) {
            effects.push(Effect::OtherRouteAnswered(answered));
        }
    }

    fn stop_trial(&mut self, effects: &mut Vec<Effect>) {
        if matches!(self.tried, Some(Progress::Running { .. })) {
            self.tried = Some(Progress::Dropped);
            effects.push(Effect::Stop(Runner::Trial));
        }
    }

    fn end_trial(&mut self, how: Trialled, effects: &mut Vec<Effect>) {
        if let Some(trial) = self.trial.take() {
            effects.push(Effect::TrialEnded {
                route: trial.route,
                how,
            });
        }
    }

    fn win(&mut self, now: Time, runner: Runner, effects: &mut Vec<Effect>) {
        if self.verdict == Verdict::Open {
            self.verdict = Verdict::Won {
                losers_until: now.after(LOSER_GRACE),
            };
            self.drop_steps(|progress| progress == Progress::Waiting);
            if !self.confirms
                && let Runner::Step(index) = runner
            {
                effects.extend(self.steps[index].moves_to.map(Effect::MovedTo));
            }
            if self.confirms && self.asks_first_route(runner) {
                effects.push(Effect::FirstRouteWon);
            }
            effects.push(Effect::Won(runner));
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
            let due = self.due(index).is_some_and(|at| now >= at);
            let first_failed = matches!(self.progress[0], Progress::Failed { .. });
            let retryable = |of: &usize| self.progress[*of] == Progress::Failed { retryable: true };
            let starts = match self.tried {
                Some(tried) if step.repeats_trial => {
                    let failed = tried == Progress::Failed { retryable: true };
                    if due && !failed {
                        self.progress[index] = Progress::Dropped;
                    }
                    due && failed
                }
                _ => {
                    due || step.on_first_error && first_failed
                        || step.on_retryable_error_of.iter().any(retryable)
                }
            };
            if starts {
                self.progress[index] = Progress::Running { since: now };
                effects.push(Effect::Start {
                    runner: Runner::Step(index),
                    endpoint: step.endpoint,
                });
                if self.confirms {
                    effects.extend(step.moves_to.map(Effect::MovedTo));
                }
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
        first_route: bool,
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
                if runner == Runner::Trial || self.answer.is_none() {
                    self.answer = Some(text);
                }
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
                Effect::TrialEnded { route, how } => {
                    self.owner
                        .change(|routes, now| routes.trial_ended(now, route, how));
                }
                Effect::AnsweredAsUsual => {
                    self.owner
                        .change(|routes, now| routes.answered_as_usual(now));
                }
                Effect::OtherRouteAnswered(answered) => {
                    self.owner
                        .change(|routes, _| routes.other_route_answered(answered));
                }
                Effect::FirstRouteWon => self.owner.change(|routes, _| routes.first_route_won()),
                Effect::Won(runner) => {
                    let text = self.answer.take().unwrap_or_default();
                    self.outcome = Some(Outcome::Won {
                        first_route: self.race.asks_first_route(runner),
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
            if let Effect::TrialEnded { route, how } = effect {
                self.owner
                    .change(|routes, now| routes.trial_ended(now, route, how));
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
