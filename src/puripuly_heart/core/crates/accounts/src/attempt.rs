use std::sync::Arc;
use std::time::{Duration, Instant};

use jiff::Timestamp;
use puripuly_base::{Failure, FailureCategory};
use puripuly_secrets::{ManagedIdentity, Proof, Secret};
use puripuly_signin::loopback::{Loopback, Service};
use serde_json::json;
use tokio::sync::watch;
use url::Url;

use crate::Source;
use crate::broker::{Broker, Question};
use crate::hardware;
use crate::installation::now;
use crate::machine::{
    Edit, Effect, Event, Exchanged, Goal, Issued, Machine, Outside, ReleaseSpent, Standing, Write,
};
use crate::owner::{Inner, Phase, Refusal};
use crate::refusal::{Causes, Halt, ReleaseTrouble};
use crate::ticket::Ticket;

const RETRY: &str = "discord_auth.error.retry";
const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
const REASON: &str = "llm_start";
const BUDGET_USD: f64 = 0.07;
const ML_DSA_44: &str = "ml-dsa-44";
const LONGEST_SIGN_IN: i64 = 300;

pub enum Proving {
    Discord {
        open_browser: bool,
    },
    Qq {
        identity: String,
        credential: Secret,
    },
    Nothing,
}

pub struct Attempt<'a> {
    inner: &'a Inner,
    broker: Broker,
    goal: Goal,
    proving: Proving,
    grant: Option<Grant>,
    causes: Causes,
    pub changed: bool,
}

pub struct ReleaseWait {
    pub until: Instant,
    pub failure: Failure,
}

struct Grant {
    identity: Arc<ManagedIdentity>,
    code: String,
    state: String,
    redirect_uri: String,
    hardware_hash: String,
    salt_version: i64,
    nonce: String,
}

impl<'a> Attempt<'a> {
    pub fn new(inner: &'a Inner, goal: Goal, proving: Proving) -> Self {
        Self {
            broker: Broker::new(inner.clients.clone(), inner.installation.origin()),
            inner,
            goal,
            proving,
            grant: None,
            causes: Causes::default(),
            changed: false,
        }
    }

    pub async fn run(&mut self, mut cancelled: watch::Receiver<bool>) -> Result<(), Refusal> {
        let (kept, unreadable) = self.inner.saved.read().await;
        self.causes.storage = unreadable;
        let (mut machine, mut effect) = Machine::begin(self.goal, kept);
        loop {
            let event = match effect {
                Effect::End(Ok(())) => return Ok(()),
                Effect::End(Err(trouble)) => {
                    let causes = std::mem::take(&mut self.causes);
                    return Err(Refusal::of(self.goal, trouble, causes));
                }
                Effect::Write(write) => self.write(write).await,
                Effect::Outside(outside) => tokio::select! {
                    biased;
                    _ = cancelled.wait_for(|cancelled| *cancelled) => Event::Cancel,
                    event = self.perform(outside) => event,
                },
            };
            effect = machine.on_event(event);
        }
    }

    async fn write(&mut self, write: Write) -> Event {
        self.changed |= match &write {
            Write::Key(..) | Write::Binding(..) => true,
            Write::Settings(edit) => !matches!(edit, Edit::Claim(_) | Edit::Begin(..)),
            _ => false,
        };
        match self.inner.saved.write(write).await {
            Ok(()) => Event::Written(true),
            Err(failure) => {
                self.inner.report(failure.clone());
                self.causes.storage = Some(failure);
                Event::Written(false)
            }
        }
    }

    async fn perform(&mut self, outside: Outside) -> Event {
        match outside {
            Outside::Authorize => match self.authorize().await {
                Ok(ticket) => Event::Authorized(Some(ticket)),
                Err(halt) => {
                    self.causes.halt = Some(halt);
                    Event::Authorized(None)
                }
            },
            Outside::Issue(ticket) => {
                let (issued, rejection) = self.issue(&ticket).await;
                if rejection.is_some() {
                    self.causes.request = rejection;
                }
                Event::Issued(issued)
            }
            Outside::Status(ticket) => {
                self.recovering();
                let source = self.goal.source();
                let (standing, rejection) =
                    self.broker.ask(Question::Status, source, &ticket).await;
                self.causes.question = rejection;
                Event::Status(standing.unwrap_or(Standing::Unanswered))
            }
            Outside::Resume(ticket) => {
                let source = self.goal.source();
                let (standing, rejection) =
                    self.broker.ask(Question::Resume, source, &ticket).await;
                if standing.is_none() {
                    self.causes.request = rejection;
                } else {
                    self.causes.question = rejection;
                }
                Event::Resumed(standing)
            }
            Outside::Acknowledge(receipt) => {
                let (answer, rejection) = self.broker.acknowledge(&receipt).await;
                self.causes.question = rejection;
                Event::Acknowledged(answer)
            }
            Outside::Exchange => match self.exchange().await {
                Ok(exchanged) => Event::Exchanged(Ok(exchanged)),
                Err(trouble) => {
                    if let Some(ms) = trouble.wait_ms {
                        *self.inner.release_wait() = Some(ReleaseWait {
                            until: Instant::now() + Duration::from_millis(ms),
                            failure: trouble.halt.failure.clone(),
                        });
                    }
                    self.causes.halt = Some(trouble.halt);
                    Event::Exchanged(Err(ReleaseSpent(trouble.spent)))
                }
            },
            Outside::Pause { ms } => {
                tokio::time::sleep(Duration::from_millis(ms)).await;
                Event::Paused
            }
        }
    }

    fn recovering(&self) {
        if matches!(self.goal, Goal::SignIn(_)) {
            self.inner.phase(Phase::RecoveryStarted, None);
        }
    }

    async fn authorize(&mut self) -> Result<Ticket, Halt> {
        let ticket = |installation_id| {
            Ticket::new(installation_id).map_err(|_| {
                let category = FailureCategory::Internal;
                Halt::new(
                    RETRY,
                    failure("operation", "random_source_failed", category),
                )
            })
        };
        let open_browser = match self.proving {
            Proving::Discord { open_browser } => open_browser,
            Proving::Qq { .. } | Proving::Nothing => {
                let id = self.inner.installation.local_id().await;
                let unusable = "qq_auth.error.local_storage_unavailable";
                return ticket(id.map_err(|failure| Halt::new(unusable, failure))?);
            }
        };
        let grant = self.at_discord(open_browser).await?;
        let installation_id = grant.identity.installation_id().to_owned();
        self.grant = Some(grant);
        ticket(installation_id)
    }

    async fn at_discord(&self, open_browser: bool) -> Result<Grant, Halt> {
        let configuration = self.inner.configuration();
        let identity = self
            .inner
            .installation
            .identity(&configuration.broker)
            .await
            .map_err(Halt::of_identity)?;
        let refused = |code, category| Halt::new(RETRY, failure("authorize", code, category));
        if identity.algorithm() != ML_DSA_44 {
            let code = "installation_rotation_required";
            return Err(refused(code, FailureCategory::Authorization));
        }
        let loopback = Loopback::bind(Service::Discord, &configuration.locale).map_err(|_| {
            let code = "discord_loopback_unavailable";
            let failure = failure("authorize", code, FailureCategory::Unavailable);
            Halt::new("discord_auth.error.loopback_unavailable", failure)
        })?;
        let redirect_uri = loopback.redirect_uri();
        let body = json!({
            "installation_id": identity.installation_id(),
            "device_public_key": identity.public_key(),
            "redirect_uri": redirect_uri,
            "app_version": APP_VERSION,
        });
        let started = self.broker.start(&body).await;
        let started = started.map_err(|rejection| Halt::at_discord(&rejection))?;
        let provider = FailureCategory::Provider;
        if started.redirect_uri != redirect_uri {
            return Err(refused("discord_redirect_mismatch", provider));
        }
        let state = state_of(&started.authorization_url)
            .ok_or_else(|| refused("discord_oauth_state_invalid", provider))?;
        let limit = time_left(&started.expires_at, Timestamp::now());
        let url = started.authorization_url;
        self.inner
            .phase(Phase::AuthorizationRequired, Some(url.clone()));
        if open_browser && !self.opens(url).await {
            let code = "discord_browser_launch_failed";
            let failure = failure("authorize", code, FailureCategory::Unavailable);
            return Err(Halt::new(
                "discord_auth.error.browser_launch_failed",
                failure,
            ));
        }
        let returned = tokio::time::timeout(limit, loopback.wait(&state))
            .await
            .map_err(|_| refused("discord_oauth_timeout", FailureCategory::Timeout))?;
        let code = returned.answer.map_err(|_| {
            refused(
                "discord_oauth_callback_error",
                FailureCategory::Authorization,
            )
        })?;
        self.inner.phase(Phase::CallbackReceived, None);
        let hardware_hash =
            hardware::hash(&started.salt).map_err(|cause| Halt::new(RETRY, cause))?;
        Ok(Grant {
            identity,
            code,
            state,
            redirect_uri,
            hardware_hash,
            salt_version: started.salt_version,
            nonce: started.nonce,
        })
    }

    async fn opens(&self, url: String) -> bool {
        let open_page = self.inner.open_page;
        let opening = tokio::task::spawn_blocking(move || open_page(&url));
        opening.await.unwrap_or(false)
    }

    async fn issue(&self, ticket: &Ticket) -> (Issued, Option<crate::rejection::Rejection>) {
        let signed_at = now();
        if let Proving::Qq {
            identity,
            credential,
        } = &self.proving
        {
            let body = json!({
                "qq_identity": identity,
                "credential": credential.expose(),
                "asserted_at": signed_at,
                "delivery_ack_supported": true,
                "installation_id": ticket.installation_id,
                "operation_id": ticket.operation_id,
                "resume_token": ticket.token.expose(),
            });
            return self.broker.assert_qq(&body, ticket).await;
        }
        let Some(grant) = &self.grant else {
            return (Issued::Unsent, None);
        };
        let model = self.inner.configuration().model;
        let proof = Proof::DiscordIssue {
            code: &grant.code,
            state: &grant.state,
            redirect_uri: &grant.redirect_uri,
            hardware_hash: &grant.hardware_hash,
            hardware_hash_salt_version: grant.salt_version,
            app_version: APP_VERSION,
            reason: REASON,
            budget_usd: BUDGET_USD,
            model: &model,
            issue_nonce: &grant.nonce,
            signed_at: &signed_at,
        };
        let body = json!({
            "code": grant.code,
            "state": grant.state,
            "installation_id": grant.identity.installation_id(),
            "device_public_key": grant.identity.public_key(),
            "redirect_uri": grant.redirect_uri,
            "hardware_hash": grant.hardware_hash,
            "hardware_hash_salt_version": grant.salt_version,
            "app_version": APP_VERSION,
            "reason": REASON,
            "budget_usd": BUDGET_USD,
            "model": model,
            "issue_nonce": grant.nonce,
            "signed_at": signed_at,
            "signature_alg": grant.identity.algorithm(),
            "signature": grant.identity.sign(&proof),
            "delivery_ack_supported": true,
            "operation_id": ticket.operation_id,
            "resume_token": ticket.token.expose(),
        });
        self.broker.issue(&body, ticket).await
    }

    async fn exchange(&self) -> Result<Exchanged, ReleaseTrouble> {
        if let Some(wait) = &*self.inner.release_wait() {
            let left = wait.until.saturating_duration_since(Instant::now());
            if !left.is_zero() {
                let ms = u64::try_from(left.as_micros().div_ceil(1000)).unwrap_or(u64::MAX);
                return Err(ReleaseTrouble {
                    wait_ms: None,
                    ..ReleaseTrouble::wait(ms, wait.failure.clone())
                });
            }
        }
        *self.inner.release_wait() = None;
        let saved = self.inner.saved.connection();
        let token = saved.release_token.unwrap_or_default();
        let hardware_hash = saved.verified_hardware_hash.unwrap_or_default();
        let (_turn, identity) = self
            .inner
            .installation
            .for_release(&token)
            .await
            .map_err(ReleaseTrouble::of_identity)?;
        let model = self.inner.configuration().model;
        let signed_at = now();
        let proof = Proof::Issue {
            release_token: &token,
            hardware_hash: &hardware_hash,
            reason: REASON,
            budget_usd: BUDGET_USD,
            model: &model,
            signed_at: &signed_at,
        };
        let body = json!({
            "installation_id": identity.installation_id(),
            "device_public_key": identity.public_key(),
            "release_token": token,
            "hardware_hash": hardware_hash,
            "reason": REASON,
            "budget_usd": BUDGET_USD,
            "model": model,
            "signed_at": signed_at,
            "signature": identity.sign(&proof),
        });
        let exchanged = self.broker.exchange(&body).await;
        exchanged.map_err(|rejection| ReleaseTrouble::of(&rejection))
    }
}

pub fn log(goal: Goal, result: &Result<(), Refusal>) {
    let text = |refusal: &Refusal| {
        let message = refusal.message.as_ref();
        message
            .map_or("none", |message| message.id.as_str())
            .to_owned()
    };
    match (goal, result) {
        (Goal::SignIn(Source::Discord), Err(refusal)) => {
            let class = refusal
                .failure
                .as_ref()
                .map_or("none", |failure| failure.code.as_str());
            log::warn!(
                "[ManagedAuth] Discord auth failed: message_key={} class={class}",
                text(refusal)
            );
        }
        (Goal::SignIn(Source::Qq), Err(refusal)) => {
            let code = text(refusal);
            let category = refusal.failure.as_ref().map_or("none", |failure| {
                failure.causes.first().unwrap_or(failure).code.as_str()
            });
            log::warn!("[QQAuth] failure stage=sign_in code={code} category={category}");
        }
        (Goal::SignIn(Source::Qq), Ok(())) => {
            log::info!("[QQAuth] success stage=sign_in code=ready category=none");
        }
        _ => {}
    }
}

fn state_of(authorization_url: &str) -> Option<String> {
    let url = Url::parse(authorization_url).ok()?;
    let mut states = url
        .query_pairs()
        .filter(|(name, value)| name == "state" && !value.is_empty())
        .map(|(_, value)| value.into_owned());
    let state = states.next()?;
    states.next().is_none().then_some(state)
}

fn time_left(expires_at: &str, now: Timestamp) -> Duration {
    let left = expires_at.parse::<Timestamp>().ok().map(|until| {
        let seconds = until.as_second() - now.as_second();
        seconds.clamp(1, LONGEST_SIGN_IN)
    });
    Duration::from_secs(left.unwrap_or(LONGEST_SIGN_IN).unsigned_abs())
}

fn failure(operation: &str, code: &str, category: FailureCategory) -> Failure {
    Failure::new("managed_auth", operation, code, category)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sign_in_lasts_as_long_as_the_broker_allows_but_no_longer_than_five_minutes() {
        let now = "2026-04-08T06:00:00Z".parse().unwrap();
        for (expires_at, seconds) in [
            ("2026-04-08T06:00:45.000Z", 45),
            ("2026-04-08T15:00:45+09:00", 45),
            ("2026-04-08T06:10:00.000Z", 300),
            ("2026-04-08T05:59:00.000Z", 1),
            ("soon", 300),
        ] {
            assert_eq!(
                time_left(expires_at, now).as_secs(),
                seconds,
                "{expires_at}"
            );
        }
    }

    #[test]
    fn an_authorization_page_carries_exactly_one_state() {
        for (query, state) in [
            ("client_id=1&state=a%2Fb", Some("a/b")),
            ("client_id=1", None),
            ("state=", None),
            ("state=a&state=b", None),
        ] {
            let address = format!("https://discord.com/oauth2/authorize?{query}");
            assert_eq!(state_of(&address).as_deref(), state, "{query}");
        }
        assert_eq!(state_of("state=a"), None);
    }
}
