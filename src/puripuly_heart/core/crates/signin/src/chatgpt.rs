mod failure;
mod oauth;
mod owner;
pub mod session;

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use puripuly_base::{Failure, FailureCategory};
use puripuly_network::HttpClients;
use puripuly_secrets::{Secret, SecretStore};
use puripuly_translation::Disposition;
use puripuly_translation::chatgpt::{Access, AccessTokens, NoToken};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, mpsc, oneshot, watch};
use tokio::time::Instant;
use uuid::Uuid;

use self::failure::Phase;
use self::oauth::Authorization;
use self::owner::{Command, Owner};
use self::session::Grant;
use crate::Report;
use crate::loopback::{Loopback, Service};

pub const REFRESH_TOKEN: &str = "chatgpt_refresh_token";
pub const CLIENT_ID: &str = "chatgpt_client_id";
const HOST_ID: &str = "chatgpt_host_id";
const ACCOUNT: &str = "chatgpt_account";
const RETURNS_WITHIN: Duration = Duration::from_secs(600);

pub struct Setup {
    pub secrets: SecretStore,
    pub http: HttpClients,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Status {
    pub signed_in: Option<bool>,
    pub email: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SignedIn {
    pub first: bool,
}

#[derive(Clone, Copy)]
struct Person<'a> {
    locale: &'a str,
    show: &'a (dyn Fn(&str) -> bool + Send + Sync),
    may_store: &'a (dyn Fn() -> bool + Send + Sync),
}

#[derive(Debug)]
pub struct SignInFailed {
    pub code: String,
    pub failure: Failure,
}

#[derive(Debug)]
pub struct SignedOut {
    pub remote_revoked: bool,
    pub local_credentials_removed: bool,
    pub failure: Option<Failure>,
}

#[derive(Clone)]
pub struct ChatGptHandle {
    commands: mpsc::UnboundedSender<Command>,
    generation: watch::Receiver<u64>,
    status: watch::Receiver<Status>,
    reports: mpsc::UnboundedSender<Report>,
    secrets: SecretStore,
    http: HttpClients,
    signing_in: Arc<Mutex<()>>,
}

#[derive(Serialize, Deserialize)]
struct StoredAccount {
    subject: String,
    email: Option<String>,
}

impl StoredAccount {
    fn to_secret(&self) -> Secret {
        Secret::from(serde_json::to_string(self).expect("strings are JSON"))
    }
}

pub fn start(setup: Setup) -> (ChatGptHandle, mpsc::UnboundedReceiver<Report>) {
    let Setup { secrets, http } = setup;
    let (reports, reported) = mpsc::unbounded_channel();
    let (commands, inbox) = mpsc::unbounded_channel();
    let (generation, generations) = watch::channel(0);
    let (status, statuses) = watch::channel(Status::default());
    let owner = Owner::new(
        secrets.clone(),
        http.clone(),
        reports.clone(),
        generation,
        status,
    );
    tokio::spawn(owner.run(inbox));
    let handle = ChatGptHandle {
        commands,
        generation: generations,
        status: statuses,
        reports,
        secrets,
        http,
        signing_in: Arc::default(),
    };
    (handle, reported)
}

impl ChatGptHandle {
    pub fn watch(&self) -> watch::Receiver<Status> {
        self.status.clone()
    }

    pub async fn look(&self) {
        let (done, looked) = oneshot::channel();
        let _ = self.commands.send(Command::Look(done));
        let _ = looked.await;
    }

    pub async fn sign_in(
        &self,
        locale: &str,
        show: impl Fn(&str) -> bool + Send + Sync,
        may_store: impl Fn() -> bool + Send + Sync,
    ) -> Result<SignedIn, SignInFailed> {
        let result = match self.signing_in.try_lock() {
            Ok(_only_one) => {
                let person = Person {
                    locale,
                    show: &show,
                    may_store: &may_store,
                };
                self.run_sign_in(person).await
            }
            Err(_) => Err(failure::account(
                Phase::AuthorizationWait,
                "in_progress",
                FailureCategory::Unknown,
            )),
        };
        result.map_err(|failure| SignInFailed {
            code: failure
                .code
                .strip_prefix("chatgpt_")
                .unwrap_or("failed")
                .to_owned(),
            failure,
        })
    }

    pub async fn sign_out(&self) -> SignedOut {
        let (done, signed_out) = oneshot::channel();
        let _ = self.commands.send(Command::SignOut(done));
        signed_out.await.unwrap_or_else(|_| SignedOut {
            remote_revoked: false,
            local_credentials_removed: false,
            failure: Some(closed()),
        })
    }

    pub async fn close(&self) {
        let (done, closed) = oneshot::channel();
        let _ = self.commands.send(Command::Close(done));
        let _ = closed.await;
    }

    async fn run_sign_in(&self, person: Person<'_>) -> Result<SignedIn, Failure> {
        let mut client_id = self.read(CLIENT_ID).await?;
        let first = client_id.is_none();
        let account = self.read(ACCOUNT).await?;
        let hint = account.as_ref().filter(|_| !first).and_then(email);
        let host_id = self.host_id().await?;
        let deadline = Instant::now() + RETURNS_WITHIN;
        let refused = match self
            .attempt(person, &host_id, &mut client_id, hint.as_deref(), deadline)
            .await
        {
            Err(failure) if failure.code == "chatgpt_invalid_grant" => failure,
            result => return result.map(|()| SignedIn { first }),
        };
        let result = self
            .attempt(person, &host_id, &mut client_id, hint.as_deref(), deadline)
            .await;
        let outcome = match &result {
            Ok(_) => "succeeded",
            Err(failure) if failure.code == refused.code => "invalid_grant",
            Err(_) => "failed",
        };
        let _ = self.reports.send(Report {
            failure: refused.with("retry_outcome", outcome),
            disposition: if result.is_ok() {
                Disposition::Recovered
            } else {
                Disposition::Degraded
            },
        });
        result.map(|()| SignedIn { first })
    }

    async fn attempt(
        &self,
        person: Person<'_>,
        host_id: &str,
        known: &mut Option<Secret>,
        hint: Option<&str>,
        deadline: Instant,
    ) -> Result<(), Failure> {
        let authentication =
            |phase, code| failure::account(phase, code, FailureCategory::Authentication);
        let loopback = Loopback::bind(Service::ChatGpt, person.locale).map_err(|error| {
            let category = FailureCategory::Connectivity;
            failure::account(Phase::LoopbackBind, "loopback_unavailable", category)
                .with("error", format!("{:?}", error.kind()))
        })?;
        let (port, redirect_uri) = (loopback.port(), loopback.redirect_uri());
        let reused = known.is_some();
        let asked = Authorization::new();
        let registered = known.as_ref().map(Secret::expose);
        (person.show)(&asked.url(&redirect_uri, host_id, registered, hint));
        let waiting = loopback.wait(&asked.state);
        let returned = tokio::time::timeout_at(deadline, waiting).await;
        let returned = returned.map_err(|_| {
            failure::account(
                Phase::AuthorizationWait,
                "timeout",
                FailureCategory::Timeout,
            )
        })?;
        let code = returned.answer.map_err(|error| {
            let code = match error.as_str() {
                "access_denied" => "access_denied",
                _ => "authorization_failed",
            };
            authentication(Phase::AuthorizationWait, code)
        })?;
        let client_id = match (returned.client_id, known.as_ref()) {
            (None, Some(known)) => known.expose().to_owned(),
            (Some(given), Some(known)) if given != known.expose() => {
                return Err(authentication(Phase::AuthorizationWait, "client_mismatch"));
            }
            (Some(given), _) if given != oauth::UNREGISTERED_CLIENT => given,
            _ => {
                let code = "registration_incomplete";
                return Err(authentication(Phase::AuthorizationWait, code));
            }
        };
        *known = Some(Secret::from(client_id.clone()));
        let issued = oauth::exchange(
            &self.http,
            &client_id,
            &code,
            &asked.verifier,
            &redirect_uri,
        )
        .await
        .map_err(|failure| {
            failure
                .with("client_id_reused", reused)
                .with("loopback_port", port)
        })?;
        let Some(id_token) = issued.id_token else {
            let code = "invalid_id_token";
            return Err(authentication(Phase::IdentityVerification, code));
        };
        let identity = oauth::identify(&self.http, &id_token, &client_id, &asked.nonce).await?;
        if !issued.plan_usage {
            return Err(authentication(
                Phase::IdentityVerification,
                "plan_scope_missing",
            ));
        }
        let account = StoredAccount {
            subject: identity.subject,
            email: identity.email,
        };
        let grant = Grant {
            client_id: Secret::from(client_id),
            account: account.to_secret(),
            tokens: issued.tokens,
        };
        if !(person.may_store)() {
            return Err(authentication(Phase::CredentialStore, "cancelled"));
        }
        let (done, stored) = oneshot::channel();
        let _ = self.commands.send(Command::Store(grant, done));
        stored.await.unwrap_or_else(|_| Err(closed()))
    }

    async fn read(&self, name: &str) -> Result<Option<Secret>, Failure> {
        self.secrets
            .get(name)
            .await
            .map_err(|cause| failure::storage(Phase::SecretRead, "secret_read_failed", cause))
    }

    async fn host_id(&self) -> Result<String, Failure> {
        if let Some(host_id) = self.read(HOST_ID).await? {
            return Ok(host_id.expose().to_owned());
        }
        let host_id = format!("urn:uuid:{}", Uuid::new_v4());
        self.secrets
            .set(HOST_ID, Secret::from(host_id.clone()))
            .await
            .map_err(|cause| {
                failure::storage(Phase::CredentialStore, "credential_store_failed", cause)
            })?;
        Ok(host_id)
    }
}

impl AccessTokens for ChatGptHandle {
    fn access(&self) -> Access<'_> {
        Box::pin(async {
            let (answer, answered) = oneshot::channel();
            let _ = self.commands.send(Command::Wanted(answer));
            answered
                .await
                .unwrap_or_else(|_| Err(NoToken::Unavailable(closed())))
        })
    }

    fn refused(&self, generation: u64) {
        let _ = self.commands.send(Command::Refused(generation));
    }

    fn generation(&self) -> watch::Receiver<u64> {
        self.generation.clone()
    }
}

fn email(account: &Secret) -> Option<String> {
    let account: StoredAccount = serde_json::from_str(account.expose()).ok()?;
    account.email.filter(|email| !email.is_empty())
}

fn closed() -> Failure {
    failure::account(Phase::SecretRead, "closed", FailureCategory::Internal)
}

fn wall_clock() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as u64)
}
