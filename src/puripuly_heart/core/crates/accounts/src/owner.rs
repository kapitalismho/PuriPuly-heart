use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use puripuly_base::{Failure, FailureCategory};
use puripuly_messages::Message;
use puripuly_network::HttpClients;
use puripuly_secrets::{Secret, SecretStore, names};
use puripuly_settings::{Keeper, ManagedConnection};
use tokio::sync::{mpsc, watch};

use crate::attempt::{self, Attempt, Proving, ReleaseWait};
use crate::machine::Goal;
use crate::saved::{Saved, key_name, stopped};
use crate::usage::{self, Usage};
use crate::{HeldKey, Installation, Source, held_key};

pub struct Setup {
    pub configuration: Configuration,
    pub connection: ManagedConnection,
    pub keeper: Keeper,
    pub secrets: SecretStore,
    pub clients: HttpClients,
    pub loopback_broker: bool,
    pub open_page: fn(&str) -> bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Configuration {
    pub broker: String,
    pub selected: Option<Source>,
    pub model: String,
    pub locale: String,
}

pub enum SignIn {
    Discord {
        open_browser: bool,
    },
    Qq {
        identity: String,
        credential: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    ActionRequired,
    Rejected,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug)]
pub struct Refusal {
    pub refused: Refused,
    pub code: &'static str,
    pub message: Option<Message>,
    pub failure: Option<Failure>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Starting,
    AuthorizationRequired,
    CallbackReceived,
    RecoveryStarted,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SigningIn {
    pub source: Source,
    pub phase: Phase,
    pub authorization_url: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trial {
    NotClaimed,
    BlockedByOtherSignIn,
    SignInPending,
    Active,
    Exhausted,
    Claimed,
    ClaimedWithoutKey,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Looked {
    Found,
    Missing,
    Unreadable,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    pub provider: Option<Source>,
    pub available: bool,
    pub key_present: bool,
    pub trial: Trial,
    pub remaining_percent: Option<u8>,
    pub percent_is_stale: bool,
    pub usage_failure: Option<Failure>,
    pub sign_in: Option<SigningIn>,
}

#[derive(Clone, Debug)]
pub enum Report {
    KeyChanged,
    TrialUsedUp,
    Failed(Failure),
}

#[derive(Clone)]
pub struct AccountsHandle(Arc<Inner>);

pub(crate) struct Inner {
    pub(crate) saved: Saved,
    pub(crate) clients: HttpClients,
    pub(crate) installation: Installation,
    pub(crate) open_page: fn(&str) -> bool,
    usage_address: String,
    configuration: watch::Sender<Configuration>,
    turn: tokio::sync::Mutex<()>,
    observing: tokio::sync::Mutex<()>,
    signing: Mutex<Option<watch::Sender<bool>>>,
    stopping: watch::Sender<bool>,
    release_wait: Mutex<Option<ReleaseWait>>,
    usage: Mutex<Option<Checked>>,
    first_check: watch::Receiver<Option<bool>>,
    status: watch::Sender<Status>,
    reports: mpsc::UnboundedSender<Report>,
}

#[derive(Clone)]
struct Checked {
    scope: Scope,
    outcome: Result<Usage, Failure>,
}

type Scope = (String, Option<String>);

pub fn start(setup: Setup) -> (AccountsHandle, mpsc::UnboundedReceiver<Report>) {
    start_with(setup, usage::ADDRESS.to_owned())
}

fn start_with(
    setup: Setup,
    usage_address: String,
) -> (AccountsHandle, mpsc::UnboundedReceiver<Report>) {
    let (reports, reported) = mpsc::unbounded_channel();
    let selected = setup.configuration.selected;
    let saved = Saved::new(setup.keeper, setup.connection, setup.secrets);
    let configuration = watch::Sender::new(setup.configuration);
    let installation = Installation::new(
        saved.clone(),
        setup.clients.clone(),
        configuration.clone(),
        setup.loopback_broker,
    );
    let (checked, first_check) = watch::channel(None);
    let inner = Arc::new(Inner {
        saved,
        clients: setup.clients,
        installation,
        open_page: setup.open_page,
        usage_address,
        configuration,
        turn: tokio::sync::Mutex::default(),
        observing: tokio::sync::Mutex::default(),
        signing: Mutex::default(),
        stopping: watch::Sender::new(false),
        release_wait: Mutex::default(),
        usage: Mutex::default(),
        first_check,
        status: watch::Sender::new(Status {
            provider: selected,
            available: selected.is_some(),
            key_present: false,
            trial: Trial::Unknown,
            remaining_percent: None,
            percent_is_stale: false,
            usage_failure: None,
            sign_in: None,
        }),
        reports,
    });
    let starting = Arc::clone(&inner);
    tokio::spawn(async move {
        starting.retire_old_secrets().await;
        starting.observe().await;
        let usage = starting.check_usage(true).await;
        checked.send_replace(Some(usage.is_ok_and(|usage| usage.is_used_up())));
    });
    (AccountsHandle(inner), reported)
}

impl AccountsHandle {
    pub fn installation(&self) -> Installation {
        self.0.installation.clone()
    }

    pub fn watch(&self) -> watch::Receiver<Status> {
        self.0.status.subscribe()
    }

    pub fn configure(&self, configuration: Configuration) {
        let selected = configuration.selected;
        let previous = self.0.configuration.send_replace(configuration);
        if previous.selected == selected {
            return;
        }
        let inner = Arc::clone(&self.0);
        tokio::spawn(async move {
            inner.observe().await;
            let _ = inner.check_usage(true).await;
        });
    }

    pub async fn sign_in(&self, request: SignIn) -> Result<(), Refusal> {
        let (source, proving) = match request {
            SignIn::Discord { open_browser } => {
                (Source::Discord, Proving::Discord { open_browser })
            }
            SignIn::Qq {
                identity,
                credential,
            } => {
                let proving = Proving::Qq {
                    identity,
                    credential: credential.into(),
                };
                (Source::Qq, proving)
            }
        };
        if self.0.configuration.borrow().selected != Some(source) {
            let message = match source {
                Source::Discord => "discord_auth.error.retry",
                Source::Qq => "qq_auth.error.configuration_unavailable",
            };
            let code = "authorization_failed";
            return Err(Refusal::new(Refused::Rejected, code, Some(message)));
        }
        let cancelled = {
            let mut signing = lock(&self.0.signing);
            if signing.is_some() {
                return Err(Refusal::in_progress(Refused::Rejected));
            }
            signing.insert(watch::Sender::new(false)).subscribe()
        };
        self.0.status.send_modify(|status| {
            status.sign_in = Some(SigningIn {
                source,
                phase: Phase::Starting,
                authorization_url: None,
            });
        });
        let inner = Arc::clone(&self.0);
        accepted(async move {
            inner
                .sign_in(Goal::SignIn(source), proving, cancelled)
                .await
        })
        .await
    }

    pub fn cancel_sign_in(&self) -> bool {
        let signing = lock(&self.0.signing);
        signing
            .as_ref()
            .is_some_and(|cancel| cancel.send(true).is_ok())
    }

    pub async fn sign_out(&self, source: Source) -> Result<(), Refusal> {
        let inner = Arc::clone(&self.0);
        accepted(async move { inner.sign_out(source).await }).await
    }

    pub async fn prepare(&self) -> Result<(), Refusal> {
        if lock(&self.0.signing).is_some() {
            return Err(Refusal::in_progress(Refused::ActionRequired));
        }
        let inner = Arc::clone(&self.0);
        accepted(async move { inner.prepare().await }).await
    }

    pub async fn refresh(&self) -> Result<(), Refusal> {
        let inner = Arc::clone(&self.0);
        accepted(async move {
            inner.observe().await;
            inner.refresh().await
        })
        .await
    }

    pub async fn first_check(&self) -> bool {
        let mut check = self.0.first_check.clone();
        let mut stopping = self.0.stopping.subscribe();
        tokio::select! {
            biased;
            ended = check.wait_for(Option::is_some) => ended.is_ok_and(|found| *found == Some(true)),
            _ = stopping.wait_for(|stopping| *stopping) => false,
        }
    }

    pub async fn close(&self) {
        self.0.stopping.send_replace(true);
        self.cancel_sign_in();
        drop(self.0.turn.lock().await);
    }
}

async fn accepted(
    work: impl Future<Output = Result<(), Refusal>> + Send + 'static,
) -> Result<(), Refusal> {
    tokio::spawn(work).await.unwrap_or_else(|_| {
        let refusal = Refusal::new(Refused::Failed, "managed_auth_stopped", None);
        Err(refusal.with(Some(stopped())))
    })
}

impl Inner {
    pub(crate) fn configuration(&self) -> Configuration {
        self.configuration.borrow().clone()
    }

    pub(crate) fn phase(&self, phase: Phase, authorization_url: Option<String>) {
        self.status.send_modify(|status| {
            if let Some(sign_in) = &mut status.sign_in {
                sign_in.phase = phase;
                sign_in.authorization_url = authorization_url;
            }
        });
    }

    pub(crate) fn report(&self, failure: Failure) {
        let _ = self.reports.send(Report::Failed(failure));
    }

    pub(crate) fn release_wait(&self) -> MutexGuard<'_, Option<ReleaseWait>> {
        lock(&self.release_wait)
    }

    async fn sign_in(
        self: Arc<Self>,
        goal: Goal,
        proving: Proving,
        cancelled: watch::Receiver<bool>,
    ) -> Result<(), Refusal> {
        let result = {
            let _turn = self.turn.lock().await;
            self.attempt(goal, proving, cancelled).await
        };
        attempt::log(goal, &result);
        lock(&self.signing).take();
        self.status.send_modify(|status| status.sign_in = None);
        if result.is_ok() {
            let inner = Arc::clone(&self);
            tokio::spawn(async move { inner.check_usage(true).await });
        }
        result
    }

    async fn prepare(self: Arc<Self>) -> Result<(), Refusal> {
        let result = {
            let _turn = self.turn.lock().await;
            let Some(source) = self.configuration.borrow().selected else {
                let code = "configuration_unavailable";
                return Err(Refusal::new(Refused::Rejected, code, None));
            };
            if self
                .check_usage(false)
                .await
                .is_ok_and(|usage| usage.is_used_up())
            {
                self.used_up().await;
                return Err(Refusal::used_up());
            }
            let cancelled = self.stopping.subscribe();
            self.attempt(Goal::Prepare(source), Proving::Nothing, cancelled)
                .await
        };
        if result.is_ok() {
            let inner = Arc::clone(&self);
            tokio::spawn(async move { inner.check_usage(true).await });
        }
        result
    }

    async fn attempt(
        &self,
        goal: Goal,
        proving: Proving,
        cancelled: watch::Receiver<bool>,
    ) -> Result<(), Refusal> {
        let mut attempt = Attempt::new(self, goal, proving);
        let result = attempt.run(cancelled).await;
        self.observe().await;
        if attempt.changed && result.is_err() {
            let _ = self.reports.send(Report::KeyChanged);
        }
        result
    }

    async fn sign_out(&self, source: Source) -> Result<(), Refusal> {
        let _turn = self.turn.lock().await;
        let saved = self.saved.connection();
        if is_pending(&saved) {
            let code = "resolve_pending_managed_authorization";
            return Err(Refusal::new(Refused::ActionRequired, code, None));
        }
        let failed =
            |failure| Refusal::new(Refused::Failed, "persistence_failed", None).with(Some(failure));
        let secrets = self.saved.secrets();
        let others: &[&str] = match source {
            Source::Discord => &[
                names::OPENROUTER_MANAGED_USER,
                names::OPENROUTER_MANAGED_USER_INSTALLATION,
            ],
            Source::Qq => &[],
        };
        let key = key_name(source);
        if self.saved.find(key).await.map_err(failed)?.is_none() {
            return Err(Refusal::new(Refused::Rejected, "not_authorized", None));
        }
        let mut removed = Vec::new();
        let mut result = Ok(());
        for name in std::iter::once(&key).chain(others) {
            match secrets.replace(name, None).await {
                Ok(previous) => removed.push(previous),
                Err(failure) => {
                    result = Err(failure);
                    break;
                }
            }
        }
        if result.is_ok() && self.configuration.borrow().selected == Some(source) {
            result = self
                .saved
                .change(|saved| {
                    saved.active_managed_credential_ref = None;
                    saved.active_managed_expires_at = None;
                    saved.founder_letter_seen_credential_ref = None;
                })
                .await;
        }
        if result.is_err() {
            for previous in removed.into_iter().rev() {
                if let Err(failure) = secrets.restore(previous).await {
                    self.report(failure);
                }
            }
        }
        self.observe().await;
        result.map_err(failed)
    }

    async fn retire_old_secrets(&self) {
        for name in [
            names::OPENROUTER_MANAGED_QQ_STATUS_AUTH,
            names::OPENROUTER_MANAGED_QQ_OPERATION_AUTH,
        ] {
            if let Err(failure) = self.saved.secrets().delete(name).await {
                self.report(failure);
            }
        }
    }

    async fn observe(&self) {
        let _turn = self.observing.lock().await;
        let selected = self.configuration.borrow().selected;
        let looked = self.look(selected).await;
        let saved = self.saved.connection();
        let trial = trial(&saved, selected, looked);
        let scope = scope(&saved);
        let checked = lock(&self.usage).clone();
        self.status.send_modify(|status| {
            status.provider = selected;
            status.available = selected.is_some();
            status.key_present = selected.is_some() && looked == Looked::Found;
            status.trial = trial;
            status.remaining_percent = None;
            status.percent_is_stale = false;
            status.usage_failure = None;
            let Some(checked) = checked else { return };
            let current = selected.is_some() && scope == checked.scope;
            match checked.outcome {
                Ok(usage) if current => {
                    status.remaining_percent = usage.percent();
                    if trial == Trial::Active && usage.is_used_up() {
                        status.trial = Trial::Exhausted;
                    }
                }
                Ok(_) => status.percent_is_stale = true,
                Err(failure) => status.usage_failure = current.then_some(failure),
            }
        });
    }

    async fn look(&self, selected: Option<Source>) -> Looked {
        let saved = self.saved.connection();
        if is_pending(&saved) || selected.is_none() && !saved.local_managed_claim_sources.is_empty()
        {
            return Looked::Missing;
        }
        if let Some(source) = selected {
            return match self.usable_key(source).await {
                Ok(Some(_)) => Looked::Found,
                Ok(None) => Looked::Missing,
                Err(failure) => {
                    self.report(failure);
                    Looked::Unreadable
                }
            };
        }
        let mut looked = Looked::Missing;
        for source in Source::ALL {
            match self.saved.find(key_name(source)).await {
                Ok(Some(_)) => return Looked::Found,
                Ok(None) => {}
                Err(failure) => {
                    self.report(failure);
                    looked = Looked::Unreadable;
                }
            }
        }
        looked
    }

    async fn usable_key(&self, source: Source) -> Result<Option<Secret>, Failure> {
        let failed = |code| {
            let category = FailureCategory::Persistence;
            Failure::new("managed_auth", "secret_observation", code, category)
        };
        match held_key(source, &self.saved.connection(), self.saved.secrets()).await {
            HeldKey::Usable(key) => Ok(Some(key)),
            HeldKey::Missing => Ok(None),
            HeldKey::Conflict => Err(failed("managed_claim_conflict")),
            HeldKey::Unreadable(cause) => {
                Err(failed("managed_account_observation_failed").because(cause))
            }
        }
    }

    async fn check_usage(&self, shows_letter: bool) -> Result<Usage, Option<Failure>> {
        let Some(source) = self.configuration.borrow().selected else {
            lock(&self.usage).take();
            self.observe().await;
            return Err(None);
        };
        let scope_before = scope(&self.saved.connection());
        let outcome = match self.usable_key(source).await {
            Ok(None) => {
                lock(&self.usage).take();
                self.observe().await;
                return Err(None);
            }
            Ok(Some(key)) => Usage::fetch(&self.clients, &self.usage_address, &key).await,
            Err(failure) => Err(failure),
        };
        let saved = self.saved.connection();
        if scope(&saved) != scope_before || self.configuration.borrow().selected != Some(source) {
            lock(&self.usage).take();
            self.observe().await;
            return Err(None);
        }
        *lock(&self.usage) = Some(Checked {
            scope: scope_before,
            outcome: outcome.clone(),
        });
        self.observe().await;
        match outcome {
            Ok(usage) => {
                let active = &saved.active_managed_credential_ref;
                if shows_letter
                    && usage.is_used_up()
                    && active.is_some()
                    && saved.founder_letter_seen_credential_ref != *active
                {
                    self.used_up().await;
                }
                Ok(usage)
            }
            Err(failure) => {
                if shows_letter {
                    self.report(failure.clone());
                }
                Err(Some(failure))
            }
        }
    }

    async fn used_up(&self) {
        if let Err(failure) = self.saved.mark_letter_seen().await {
            self.report(failure);
        }
        let _ = self.reports.send(Report::TrialUsedUp);
    }

    async fn refresh(&self) -> Result<(), Refusal> {
        match self.check_usage(false).await {
            Ok(usage) if usage.is_used_up() => Err(Refusal::new(
                Refused::Failed,
                "managed_trial_exhausted",
                None,
            )),
            Ok(_) => Ok(()),
            Err(None) => Err(Refusal::new(
                Refused::ActionRequired,
                "credential_unavailable",
                None,
            )),
            Err(Some(failure)) => {
                let code = "managed_usage_refresh_failed";
                Err(Refusal::new(Refused::Failed, code, None).with(Some(failure)))
            }
        }
    }
}

fn is_pending(saved: &ManagedConnection) -> bool {
    saved.pending_managed_operation_id.is_some() || saved.pending_delivery_ack_source.is_some()
}

pub(crate) fn trial(saved: &ManagedConnection, selected: Option<Source>, looked: Looked) -> Trial {
    let claims = &saved.local_managed_claim_sources;
    let Some(source) = selected else {
        return match looked {
            _ if is_pending(saved) => Trial::SignInPending,
            _ if !claims.is_empty() => Trial::Claimed,
            Looked::Found => Trial::Claimed,
            Looked::Unreadable => Trial::Unknown,
            Looked::Missing => Trial::NotClaimed,
        };
    };
    match looked {
        _ if is_pending(saved) => Trial::SignInPending,
        _ if claims.contains(&source.other().claim()) => Trial::BlockedByOtherSignIn,
        Looked::Unreadable => Trial::Unknown,
        Looked::Found => Trial::Active,
        Looked::Missing if claims.contains(&source.claim()) => Trial::ClaimedWithoutKey,
        Looked::Missing => Trial::NotClaimed,
    }
}

fn scope(saved: &ManagedConnection) -> Scope {
    (
        saved.installation_id.clone(),
        saved.active_managed_credential_ref.clone(),
    )
}

fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests;
