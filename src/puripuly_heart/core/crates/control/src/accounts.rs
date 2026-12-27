use std::sync::Arc;

use puripuly_accounts::{self as managed, Refusal, Refused, Source, Trial};
use puripuly_base::{Channel, Failure};
use puripuly_catalog::{
    Account as Provider, AuthStatus, Base as Place, Challenge, ChatGptStatus, Commit, Diagnostic,
    Event as Happened, LogIn, Outcome, Status, Usage,
};
use puripuly_messages::{
    AccountsSignInArguments, AlertTone, ChatGptAccount, Message, OperationStatus, SignIn,
    SignInPhase, SignInProvider,
};
use puripuly_secrets::{Secret, names};
use puripuly_settings::{Connection, Settings, TranslationModel, VerifiedProvider};
use puripuly_signin::chatgpt;
use puripuly_view::{AccountsStatus, ManagedKeys, ManagedStatus};
use serde_json::Value;

use crate::answer::Answer;
use crate::core::{Core, Done, Edited, Plan, Shared};
use crate::runtime::{MayStore, Runtime, Show};
use crate::schedule::{Lane, OpId};
use crate::service;
use crate::work;

const PENDING: &str = "dashboard.managed_auth_pending";
const FAILED: &str = "operation.failed";
const USED_UP: &str = "managed_trial_exhausted";
const CANCELLED: &str = "cancelled";
const NOT_KEPT: &str = "error.openrouter_auth.setup";

pub(crate) struct Accounts {
    chatgpt: chatgpt::Status,
    managed: Option<managed::Status>,
    signing: Option<Signing>,
    last_failure: &'static str,
}

struct Signing {
    op: OpId,
    provider: Provider,
    phase: SignInPhase,
    url: Option<String>,
}

struct SigningIn<R: Runtime> {
    shared: Arc<Shared<R>>,
    op: OpId,
}

impl Default for Accounts {
    fn default() -> Self {
        Self {
            chatgpt: chatgpt::Status {
                signed_in: None,
                email: None,
            },
            managed: None,
            signing: None,
            last_failure: "none",
        }
    }
}

impl<R: Runtime> Drop for SigningIn<R> {
    fn drop(&mut self) {
        self.shared.change(|core| core.signing_ended(self.op));
    }
}

impl Accounts {
    pub fn signing_in(&self) -> bool {
        self.signing.is_some()
    }

    pub fn signing_in_managed(&self) -> bool {
        self.signing
            .as_ref()
            .is_some_and(|signing| source(signing.provider).is_some())
    }

    pub fn status(&self, settings: &Settings, key_present: bool) -> AccountsStatus {
        AccountsStatus {
            chatgpt: ChatGptAccount {
                signed_in: self.chatgpt.signed_in.unwrap_or(false),
                email: self.chatgpt.email.clone(),
                in_progress: self.signing_in_chatgpt(),
                sign_in_required: self.chatgpt_required(settings),
            },
            managed: self.managed_status(settings, key_present),
            sign_in: self.signing.as_ref().map(|signing| SignIn {
                provider: signing.provider.as_str().to_owned(),
                phase: signing.phase,
                authorization_url: signing.url.clone(),
            }),
        }
    }

    fn signing_in_chatgpt(&self) -> bool {
        self.signing
            .as_ref()
            .is_some_and(|signing| signing.provider == Provider::Chatgpt)
    }

    fn chatgpt_required(&self, settings: &Settings) -> bool {
        settings.intent.translation.connection == Connection::Chatgpt
            && self.chatgpt.signed_in != Some(true)
    }

    fn managed_status(&self, settings: &Settings, key_present: bool) -> ManagedStatus {
        let selected = service::account(&settings.intent.translation.connection);
        let status = self.managed.as_ref();
        ManagedStatus {
            provider: selected.map(|account| account.as_str().to_owned()),
            available: status.is_some_and(|status| status.available),
            selected: selected.is_some(),
            key_present,
            in_progress: self.signing_in_managed(),
            trial: status.map(|status| trial(status.trial).to_owned()),
            remaining_visible: selected.is_some(),
            remaining_percent: status.and_then(|status| status.remaining_percent),
        }
    }

    fn chatgpt_answer(&self, settings: &Settings) -> ChatGptStatus<'static> {
        ChatGptStatus {
            signed_in: self.chatgpt.signed_in,
            in_progress: self.signing_in_chatgpt(),
            sign_in_required: self.chatgpt_required(settings),
            failure: None,
        }
    }
}

impl<R: Runtime> Core<R> {
    fn begin_signing(&mut self, op: OpId, provider: Provider) -> bool {
        if self.accounts.signing.is_some() {
            return false;
        }
        self.accounts.signing = Some(Signing {
            op,
            provider,
            phase: SignInPhase::Starting,
            url: None,
        });
        true
    }

    fn signing_moved(&mut self, op: OpId, phase: SignInPhase, url: Option<&str>) {
        let Some(signing) = &mut self.accounts.signing else {
            return;
        };
        let same_page = url.is_none_or(|url| signing.url.as_deref() == Some(url));
        if signing.op != op || (signing.phase == phase && same_page) {
            return;
        }
        signing.phase = phase;
        if let Some(url) = url {
            signing.url = Some(url.to_owned());
        }
        if let Some(record) = self.operations.get(op) {
            self.events.publish(Happened::Auth {
                operation: &record.id,
                phase: phase.as_str(),
                provider: Some(signing.provider),
                authorization_url: url,
            });
        }
    }

    fn signing_ended(&mut self, op: OpId) {
        let Some(signing) = self.accounts.signing.take_if(|signing| signing.op == op) else {
            return;
        };
        if signing.url.is_some()
            && let Some(record) = self.operations.get(op)
        {
            self.events.publish(Happened::Auth {
                operation: &record.id,
                phase: "finished",
                provider: None,
                authorization_url: None,
            });
        }
    }

    pub fn managed_moved(&mut self, status: managed::Status) {
        let signing = status.sign_in.clone();
        self.accounts.managed = Some(status);
        let Some(now) = signing else { return };
        let phase = match now.phase {
            managed::Phase::Starting => return,
            managed::Phase::AuthorizationRequired => SignInPhase::AuthorizationRequired,
            managed::Phase::CallbackReceived => SignInPhase::CallbackReceived,
            managed::Phase::RecoveryStarted => SignInPhase::RecoveryStarted,
        };
        let op = self
            .accounts
            .signing
            .as_ref()
            .filter(|signing| source(signing.provider) == Some(now.source))
            .map(|signing| signing.op);
        if let Some(op) = op {
            self.signing_moved(op, phase, now.authorization_url.as_deref());
        }
    }

    pub fn chatgpt_moved(&mut self, status: chatgpt::Status) {
        let signed_in = status.signed_in;
        self.accounts.chatgpt = status;
        if self.evidence.accounts.chatgpt != signed_in {
            self.evidence_mut().accounts.chatgpt = signed_in;
        }
    }

    pub fn trial_used_up(&mut self) {
        if self.settings.uses_direct_voice(Channel::Own) {
            return;
        }
        self.launch.founder_letter = true;
        if self.translating {
            self.submit_own("translation.set", work::translate(false, false));
        }
    }

    pub fn accounts_answer(&self, place: Place<'_>, usage: Option<&Diagnostic>) -> Value {
        let accounts = &self.accounts;
        let stale = accounts
            .managed
            .as_ref()
            .is_some_and(|status| status.percent_is_stale);
        place.accounts_status(
            accounts.chatgpt_answer(&self.settings),
            &accounts.managed_status(&self.settings, self.evidence.accounts.managed),
            Usage {
                stale,
                failure: usage,
            },
        )
    }

    pub fn usage_failure(&self) -> Option<&Failure> {
        self.accounts.managed.as_ref()?.usage_failure.as_ref()
    }

    pub fn auth_answer(&self, place: Place<'_>) -> Value {
        let accounts = &self.accounts;
        let selected = service::account(&self.settings.intent.translation.connection);
        let action = if accounts.signing_in_managed() {
            "in_progress"
        } else if selected.is_none() || self.evidence.accounts.managed {
            "continue"
        } else {
            "prompt"
        };
        let challenge = accounts.signing.as_ref().and_then(|signing| {
            Some(Challenge {
                operation_id: &self.operations.get(signing.op)?.id,
                provider: signing.provider,
                authorization_url: signing.url.as_deref()?,
            })
        });
        place.auth_status(
            &self.settings,
            AuthStatus {
                action,
                prompt_kind: selected.unwrap_or(Source::Discord).as_str(),
                failure_kind: accounts.last_failure,
                challenge,
            },
            accounts.chatgpt_answer(&self.settings),
        )
    }
}

pub(crate) fn log_in<R: Runtime>(given: LogIn) -> Plan<R> {
    let provider = asked(&given);
    Plan::known(Lane::Free, move |shared: Arc<Shared<R>>, op| async move {
        shared.log_in(op, given).await
    })
    .noted("service", provider.as_str())
}

pub(crate) fn log_out<R: Runtime>(provider: Provider) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        shared.log_out(provider).await
    })
    .noted("service", provider.as_str())
}

pub(crate) fn refresh<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Free, |shared: Arc<Shared<R>>| async move {
        Ok(shared.refresh_usage().await)
    })
}

pub(crate) fn sign_out<R: Runtime>(provider: SignInProvider) -> Plan<R> {
    let provider = known(provider);
    log_out(provider).telling(move |mut answer, _| {
        if provider == Provider::Chatgpt && answer.outcome.status == Status::Applied {
            let revoked = answer.outcome.details.get("remote_revoked") == Some(&Value::Bool(true));
            let id = if revoked {
                "chatgpt_auth.signed_out"
            } else {
                answer.shown.status = OperationStatus::Degraded;
                "chatgpt_auth.signed_out_local_only"
            };
            answer.shown.message = Some(Message::new(id));
        }
        answer
    })
}

impl<R: Runtime> Shared<R> {
    pub fn sign_in(self: &Arc<Self>, core: &Core<R>, given: AccountsSignInArguments) -> Plan<R> {
        let provider = known(given.provider);
        let open_browser = given.open_browser.unwrap_or(true);
        if let Some(signing) = &core.accounts.signing {
            if signing.provider != provider {
                return Plan::answer(Answer::rejected("in_progress", PENDING));
            }
            if let Some(url) = signing.url.clone().filter(|_| open_browser) {
                let shared = self.clone();
                self.spawn(async move {
                    let opening =
                        tokio::task::spawn_blocking(move || shared.runtime.open_page(&url));
                    let _ = opening.await;
                });
            }
            let mut answer = Answer::noop();
            answer.shown.code = Some("in_progress".to_owned());
            return Plan::answer(answer);
        }
        let request = match provider {
            Provider::Qq => {
                let trimmed = |text: Option<String>| text.unwrap_or_default().trim().to_owned();
                let identity = trimmed(given.qq_identity);
                let credential = trimmed(given.credential);
                if identity.is_empty() || credential.is_empty() {
                    let message = "qq_auth.error.invalid_input";
                    return Plan::answer(Answer::rejected("invalid_input", message));
                }
                LogIn::Qq {
                    identity,
                    credential,
                }
            }
            Provider::Discord => LogIn::Discord { open_browser },
            Provider::Openrouter => LogIn::Openrouter {
                open_browser,
                key_only: true,
            },
            Provider::Chatgpt => LogIn::Chatgpt { open_browser },
        };
        let select = provider == Provider::Chatgpt && given.select_translation.unwrap_or(false);
        let enable = given.enable_translation.unwrap_or(false);
        Plan::known(Lane::Free, move |shared: Arc<Self>, op| async move {
            if select {
                shared.look_at_accounts().await;
            }
            let signed_in = |core: &mut Core<R>| core.accounts.chatgpt.signed_in == Some(true);
            if !(select && shared.look(signed_in)) {
                shared.log_in(op, request).await?;
            }
            if provider == Provider::Openrouter {
                return Ok(told("openrouter.pkce.connected"));
            }
            Ok(shared.signed_in(provider, select, enable).await)
        })
        .noted("service", provider.as_str())
    }

    pub fn cancel_sign_in(&self, core: &mut Core<R>) -> bool {
        let Some(signing) = &core.accounts.signing else {
            return false;
        };
        if source(signing.provider).is_some() {
            self.runtime.cancel_managed_sign_in();
        } else {
            core.cancel(signing.op);
        }
        true
    }

    async fn signed_in(self: &Arc<Self>, provider: Provider, select: bool, enable: bool) -> Answer {
        let name = provider.as_str();
        let halfway = |code: &str, message: &str| {
            Answer::refused(Status::Degraded, code, Message::new(message))
        };
        if select {
            let selected = self.run_own("provider.apply", select_chatgpt()).await;
            if !selected.saved() && selected.outcome.status != Status::Noop {
                return halfway("select_failed", FAILED);
            }
        }
        if enable {
            let on = self
                .run_own("translation.set", work::translate(true, false))
                .await;
            if !matches!(on.outcome.status, Status::Applied | Status::Noop) {
                let message = match provider {
                    Provider::Chatgpt => "operation.saved_not_running".to_owned(),
                    _ => format!("{name}_auth.error.translation_start_failed"),
                };
                return halfway("translation_start_failed", &message);
            }
        }
        told(&format!("{name}_auth.success"))
    }

    async fn log_in(self: &Arc<Self>, op: OpId, given: LogIn) -> Done {
        let provider = asked(&given);
        if !self.change(|core| core.begin_signing(op, provider)) {
            let reason = "authorization_failed";
            let mut answer =
                Answer::from(Outcome::not_signed_in(Status::Rejected, provider, reason));
            answer.shown.code = Some("in_progress".to_owned());
            answer.shown.message = Some(Message::new(PENDING));
            return Err(answer);
        }
        let _signing = SigningIn {
            shared: self.clone(),
            op,
        };
        match given {
            LogIn::Qq {
                identity,
                credential,
            } => {
                let request = managed::SignIn::Qq {
                    identity,
                    credential,
                };
                self.log_in_managed(provider, request).await
            }
            LogIn::Discord { open_browser } => {
                let request = managed::SignIn::Discord { open_browser };
                self.log_in_managed(provider, request).await
            }
            LogIn::Openrouter {
                open_browser,
                key_only,
            } => {
                let show = self.showing(op, open_browser);
                self.log_in_openrouter(op, show, key_only).await
            }
            LogIn::Chatgpt { open_browser } => {
                let show = self.showing(op, open_browser);
                let shared = self.clone();
                let may_store = Box::new(move || shared.finishes(op));
                self.log_in_chatgpt(show, may_store).await
            }
        }
    }

    fn showing(self: &Arc<Self>, op: OpId, open: bool) -> Show {
        let shared = self.clone();
        Box::new(move |url| {
            shared.change(|core| {
                core.signing_moved(op, SignInPhase::AuthorizationRequired, Some(url));
            });
            !open || shared.runtime.open_page(url)
        })
    }

    async fn log_in_managed(
        self: &Arc<Self>,
        provider: Provider,
        request: managed::SignIn,
    ) -> Done {
        let refusal = match self.runtime.sign_in_managed(request).await {
            Ok(()) => {
                let renewed = self.account_changed().await;
                let failure = if renewed.outcome.status == Status::Degraded {
                    "runtime_degraded"
                } else {
                    "none"
                };
                self.change(|core| core.accounts.last_failure = failure);
                return Ok(Outcome::signed_in(renewed.outcome, provider).into());
            }
            Err(refusal) => refusal,
        };
        let kind = failure_kind(&refusal);
        self.change(|core| core.accounts.last_failure = kind);
        let Refusal {
            refused,
            code,
            message,
            failure,
        } = refusal;
        if refused == Refused::Cancelled {
            return Err(Outcome::not_signed_in(Status::Cancelled, provider, code).into());
        }
        let status = refused_status(refused);
        let resumable = refused == Refused::ActionRequired;
        let message = message.unwrap_or_else(|| {
            Message::new(match provider {
                Provider::Qq => "qq_auth.error.retry",
                _ if resumable => "discord_auth.error.recovery_pending",
                _ => "discord_auth.error.retry",
            })
        });
        if provider == Provider::Discord {
            self.alert(message.clone());
        }
        let mut answer = Answer::from(Outcome::not_signed_in(status, provider, code));
        answer.shown.message = Some(message);
        answer.shown.diagnostic_id = failure.and_then(|failure| self.recorded(&failure));
        Err(answer)
    }

    async fn log_in_openrouter(self: &Arc<Self>, op: OpId, show: Show, key_only: bool) -> Done {
        let provider = Provider::Openrouter;
        let refused = |outcome: Outcome, reason: Message| {
            self.alert(reason);
            let mut answer = Answer::from(outcome);
            answer.shown.message = Some(Message::new("openrouter.pkce.failed"));
            answer
        };
        let key = match self.runtime.sign_in_openrouter(show).await {
            Ok(key) => key,
            Err(failure) => {
                self.failures.report(&failure);
                let reason = "authorization_failed";
                let outcome = Outcome::not_signed_in(Status::Failed, provider, reason);
                return Err(refused(outcome, puripuly_translation::message(&failure)));
            }
        };
        if !self.finishes(op) {
            let cancelled = Outcome::not_signed_in(Status::Cancelled, provider, CANCELLED);
            return Err(cancelled.into());
        }
        let saved = self
            .run_own("auth.login", keep_openrouter(key, key_only))
            .await;
        if !saved.saved() {
            let outcome = saved.outcome.with("provider", provider.as_str());
            return Err(refused(outcome, Message::new(NOT_KEPT)));
        }
        Ok(Outcome::signed_in(saved.outcome, provider).into())
    }

    async fn log_in_chatgpt(self: &Arc<Self>, show: Show, may_store: MayStore) -> Done {
        match self.runtime.sign_in_chatgpt(show, may_store).await {
            Ok(signed_in) => {
                self.change(|core| core.chatgpt_moved(self.runtime.chatgpt()));
                self.account_changed().await;
                Ok(Outcome::chatgpt_signed_in(signed_in.first).into())
            }
            Err(failed) if failed.code == CANCELLED => {
                let provider = Provider::Chatgpt;
                Err(Outcome::not_signed_in(Status::Cancelled, provider, CANCELLED).into())
            }
            Err(failed) => {
                let recorded = Diagnostic(self.failures.report(&failed.failure));
                let outcome = Outcome::chatgpt_not_signed_in(&failed.code, &recorded);
                let mut answer = Answer::from(outcome);
                answer.shown.message = Some(Message::new(match failed.code.as_str() {
                    "access_denied" => "chatgpt_auth.error.access_denied",
                    "plan_scope_missing" => "chatgpt_auth.error.plan_not_enabled",
                    "timeout" => "chatgpt_auth.error.timeout",
                    "loopback_unavailable" => "chatgpt_auth.error.loopback_unavailable",
                    "invalid_grant" => "chatgpt_auth.error.invalid_grant",
                    _ => "chatgpt_auth.error.retry",
                }));
                Err(answer)
            }
        }
    }

    async fn log_out(self: &Arc<Self>, provider: Provider) -> Done {
        match provider {
            Provider::Chatgpt => Ok(self.log_out_chatgpt().await),
            Provider::Openrouter => {
                let plan = work::set_key(names::OPENROUTER.to_owned(), None);
                let deleted = self.run_own("secrets.delete", plan).await;
                Ok(Outcome::signed_out(deleted.outcome, provider).into())
            }
            Provider::Discord => self.log_out_managed(provider, Source::Discord).await,
            Provider::Qq => self.log_out_managed(provider, Source::Qq).await,
        }
    }

    async fn log_out_chatgpt(self: &Arc<Self>) -> Answer {
        let translates = self.look(|core| {
            core.translating
                && !core.settings.uses_direct_voice(Channel::Own)
                && core.settings.intent.translation.connection == Connection::Chatgpt
        });
        if translates {
            self.run_own("translation.set", work::translate(false, false))
                .await;
        }
        let left = self.runtime.sign_out_chatgpt().await;
        self.change(|core| core.chatgpt_moved(self.runtime.chatgpt()));
        self.account_changed().await;
        let recorded = left
            .failure
            .map(|failure| Diagnostic(self.failures.report(&failure)));
        let (removed, revoked) = (left.local_credentials_removed, left.remote_revoked);
        Outcome::chatgpt_signed_out(removed, revoked, recorded.as_ref()).into()
    }

    async fn log_out_managed(self: &Arc<Self>, provider: Provider, source: Source) -> Done {
        let (pending, active, translates) = self.look(|core| {
            let saved = &core.settings.state.managed_connection;
            let pending = core.accounts.signing_in_managed()
                || saved.pending_delivery_ack_source.is_some()
                || saved.pending_managed_operation_id.is_some();
            let account = service::account(&core.settings.intent.translation.connection);
            let active = account.is_some_and(|account| account.as_str() == source.as_str())
                && !core.settings.uses_direct_voice(Channel::Own);
            (pending, active, active && core.translating)
        });
        if pending {
            return Err(Outcome::pending_authorization().into());
        }
        let halfway =
            |reason: &str| Answer::from(Outcome::not_signed_in(Status::Degraded, provider, reason));
        if translates {
            self.run_own("translation.set", work::translate(false, false))
                .await;
            if self.look(|core| core.translating) {
                return Err(halfway("translation_stop_failed"));
            }
        }
        let Err(refusal) = self.runtime.sign_out_managed(source).await else {
            let renewed = self.account_changed().await;
            if active && renewed.outcome.status == Status::Degraded {
                return Err(halfway("runtime_rebuild_failed"));
            }
            return Ok(Outcome::signed_out(Outcome::new(Status::Applied), provider).into());
        };
        if let Some(failure) = &refusal.failure {
            self.failures.report(failure);
        }
        if translates {
            self.run_own("translation.set", work::translate(true, false))
                .await;
            if !self.look(|core| core.translating) {
                return Err(halfway("translation_restore_failed"));
            }
        }
        Err(match refusal.refused {
            Refused::ActionRequired | Refused::Cancelled => Outcome::pending_authorization(),
            Refused::Rejected => {
                Outcome::not_signed_in(Status::Rejected, provider, "not_authorized")
            }
            Refused::Failed => {
                Outcome::new(Status::PersistenceFailed).with("provider", provider.as_str())
            }
        }
        .into())
    }

    pub async fn refresh_usage(self: &Arc<Self>) -> Answer {
        let (status, refreshed) = self.runtime.refresh_managed().await;
        let percent = status.remaining_percent;
        self.change(|core| core.managed_moved(status));
        let outcome = match refreshed {
            Ok(()) => Outcome::usage_checked(percent, false),
            Err(refusal) if refusal.code == USED_UP => Outcome::usage_checked(percent, true),
            Err(refusal) => match refusal.failure {
                Some(failure) => {
                    let refused = matches!(failure.status, Some(401 | 403));
                    let recorded = Diagnostic(self.failures.report(&failure));
                    Outcome::usage_unknown(refused, Some(&recorded))
                }
                None if refusal.code == "credential_unavailable" => Outcome::no_managed_key(),
                None => Outcome::usage_unknown(false, None),
            },
        };
        outcome.into()
    }

    pub async fn account_changed(self: &Arc<Self>) -> Answer {
        let plan = Plan::act(Lane::Ordered, |shared: Arc<Self>| async move {
            shared.read_managed_keys().await;
            let settings = shared.look(|core| core.settings.clone());
            let failures: Vec<Failure> = shared
                .renew_service(&settings)
                .await
                .err()
                .into_iter()
                .collect();
            Ok(shared.committed(&failures))
        })
        .quiet();
        self.run_own("accounts.changed", plan).await
    }

    pub async fn look_at_accounts(self: &Arc<Self>) {
        self.runtime.look_at_chatgpt().await;
        self.change(|core| core.chatgpt_moved(self.runtime.chatgpt()));
        self.read_managed_keys().await;
    }

    async fn read_managed_keys(self: &Arc<Self>) {
        let _one_at_a_time = self.reading_accounts.lock().await;
        let settings = self.look(|core| core.settings.clone());
        let keys = ManagedKeys {
            discord: service::managed_key(&settings, &self.secrets, Source::Discord).await,
            qq: service::managed_key(&settings, &self.secrets, Source::Qq).await,
        };
        self.change(|core| {
            if core.evidence.managed != keys {
                core.evidence_mut().managed = keys;
            }
            core.adopt(None, core.settings.clone());
        });
    }

    pub async fn prepare_managed(self: &Arc<Self>) -> Result<(), Option<String>> {
        let prepared = self.runtime.prepare_managed().await;
        self.read_managed_keys().await;
        prepared.map_err(|refusal| {
            if let Some(failure) = &refusal.failure {
                self.failures.report(failure);
            }
            if refusal.code == USED_UP {
                return Some(USED_UP.to_owned());
            }
            let message = refusal.message?;
            let reason = message.id.clone();
            self.alert(message);
            Some(reason)
        })
    }

    fn alert(self: &Arc<Self>, message: Message) {
        self.change(|core| core.alerts.add(message, AlertTone::Error, None));
    }

    fn recorded(&self, failure: &Failure) -> Option<String> {
        let recorded = self.failures.report(failure);
        Some(recorded.get("diagnostic_id")?.as_str()?.to_owned())
    }

    pub fn committed(&self, failures: &[Failure]) -> Answer {
        let recorded: Vec<Diagnostic> = failures
            .iter()
            .map(|failure| Diagnostic(self.failures.report(failure)))
            .collect();
        Outcome::committed(if recorded.is_empty() {
            Commit::Applied
        } else {
            Commit::Degraded(&recorded)
        })
        .into()
    }
}

fn select_chatgpt<R: Runtime>() -> Plan<R> {
    Plan::change(|held| {
        let mut settings = held.settings.clone();
        let translation = &mut settings.intent.translation;
        let (model, connection) = (TranslationModel::Gpt6Luna, Connection::Chatgpt);
        if translation.model == model && translation.connection == connection {
            return Edited::Answer(Answer::noop());
        }
        translation.previous_llm_model = None;
        translation.choose(model, connection);
        Edited::save(settings)
    })
}

fn keep_openrouter<R: Runtime>(key: Secret, key_only: bool) -> Plan<R> {
    let provider = VerifiedProvider::Openrouter;
    let proof = service::openrouter_proof(&key);
    Plan::key(names::OPENROUTER.to_owned(), Some(key)).editing(move |held| {
        let mut settings = held.settings.clone();
        let translation = &mut settings.intent.translation;
        if !key_only && service::account(&translation.connection).is_some() {
            translation.choose(translation.model.clone(), Connection::Openrouter);
        }
        settings.forget_verification(provider);
        let _ = settings.bind_verification(provider, proof);
        Edited::save(settings)
    })
}

fn asked(given: &LogIn) -> Provider {
    match given {
        LogIn::Qq { .. } => Provider::Qq,
        LogIn::Discord { .. } => Provider::Discord,
        LogIn::Openrouter { .. } => Provider::Openrouter,
        LogIn::Chatgpt { .. } => Provider::Chatgpt,
    }
}

fn known(provider: SignInProvider) -> Provider {
    match provider {
        SignInProvider::Chatgpt => Provider::Chatgpt,
        SignInProvider::Discord => Provider::Discord,
        SignInProvider::Qq => Provider::Qq,
        SignInProvider::Openrouter => Provider::Openrouter,
    }
}

fn source(provider: Provider) -> Option<Source> {
    match provider {
        Provider::Discord => Some(Source::Discord),
        Provider::Qq => Some(Source::Qq),
        Provider::Openrouter | Provider::Chatgpt => None,
    }
}

fn refused_status(refused: Refused) -> Status {
    match refused {
        Refused::ActionRequired => Status::ActionRequired,
        Refused::Rejected => Status::Rejected,
        Refused::Failed => Status::Failed,
        Refused::Cancelled => Status::Cancelled,
    }
}

fn failure_kind(refusal: &Refusal) -> &'static str {
    let message = refusal
        .message
        .as_ref()
        .map_or("", |message| message.id.as_str());
    let ends = |ends: &[&str]| ends.iter().any(|end| message.ends_with(end));
    if refusal.refused == Refused::Cancelled {
        "cancelled"
    } else if ends(&[".recovery_pending", ".delivery_ack_pending"]) {
        "idle_resumable"
    } else if ends(&[
        ".action_required",
        ".authorization_expired",
        ".other_source_pending",
    ]) {
        "action_required"
    } else {
        "failed"
    }
}

fn trial(trial: Trial) -> &'static str {
    match trial {
        Trial::NotClaimed => "not_claimed",
        Trial::BlockedByOtherSignIn => "blocked_by_other_sign_in",
        Trial::SignInPending => "sign_in_pending",
        Trial::Active => "active",
        Trial::Exhausted => "exhausted",
        Trial::Claimed => "claimed",
        Trial::ClaimedWithoutKey => "claimed_without_key",
        Trial::Unknown => "unknown",
    }
}

fn told(id: &str) -> Answer {
    let mut answer = Answer::applied();
    answer.shown.message = Some(Message::new(id));
    answer
}
