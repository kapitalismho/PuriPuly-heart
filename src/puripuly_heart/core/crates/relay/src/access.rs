use std::fmt;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use futures_util::future::{FutureExt, Shared};
use jiff::Timestamp;
use puripuly_base::{Failure, FailureCategory};
use puripuly_network::first_party::{Answer, first_party_origin};
use puripuly_network::{HttpClients, Secret, TransportError};
use puripuly_secrets::{ManagedIdentity, Proof};
use reqwest::Method;
use serde_json::{Map, Value, json};
use tokio::sync::oneshot;
use tokio::time::{Instant, sleep};
use url::Url;

use crate::failure::{Endpoint, Evidence, Problem, RelayFailure};

const TOKEN_PATH: &str = "/v1/puri/token";
const ANSWERS_WITHIN: Duration = Duration::from_secs(20);
const TRIES_AGAIN_AFTER: Duration = Duration::from_secs(1);
const LASTS: Duration = Duration::from_secs(3600);
const RENEWED_BEFORE_END: Duration = Duration::from_secs(30);
pub(crate) const MOST_READ: usize = 64 * 1024;

pub type Answering<'a, T> = Pin<Box<dyn Future<Output = Result<T, Failure>> + Send + 'a>>;

pub trait Installation: Send + Sync + 'static {
    fn identity<'a>(&'a self, broker: &'a Url) -> Answering<'a, Arc<ManagedIdentity>>;
}

impl Installation for puripuly_accounts::Installation {
    fn identity<'a>(&'a self, broker: &'a Url) -> Answering<'a, Arc<ManagedIdentity>> {
        Box::pin(Self::identity(self, broker.as_str()))
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Token(Arc<Secret>);

type Renewal = Shared<Pin<Box<dyn Future<Output = Result<Token, RelayFailure>> + Send>>>;

#[derive(Clone)]
pub struct Access(Arc<Shop>);

struct Shop {
    http: HttpClients,
    installation: Arc<dyn Installation>,
    loopback: bool,
    held: Mutex<Held>,
}

#[derive(Default)]
struct Held {
    broker: String,
    token: Option<(Token, Instant)>,
    refused: Option<(RelayFailure, Instant)>,
    renewal: Option<Renewal>,
    closed: bool,
}

impl Token {
    pub fn expose(&self) -> &str {
        self.0.expose()
    }
}

impl fmt::Debug for Token {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Token")
    }
}

impl Access {
    pub fn new(
        http: HttpClients,
        installation: Arc<dyn Installation>,
        broker: String,
        loopback: bool,
    ) -> Self {
        let held = Held {
            broker,
            ..Held::default()
        };
        Self(Arc::new(Shop {
            http,
            installation,
            loopback,
            held: Mutex::new(held),
        }))
    }

    pub fn ask(&self, broker: String) {
        self.held().broker = broker;
    }

    fn broker(&self) -> Option<Url> {
        first_party_origin(&self.held().broker, self.0.loopback)
    }

    pub async fn token(&self) -> Result<Token, RelayFailure> {
        let renewal = {
            let mut held = self.held();
            let now = Instant::now();
            if held.closed {
                return Err(Problem::AuthenticationFailed.into());
            }
            if let Some((token, until)) = &held.token
                && now < *until
            {
                return Ok(token.clone());
            }
            if let Some((refusal, until)) = &held.refused
                && now < *until
            {
                return Err(refusal.clone());
            }
            held.renewal.get_or_insert_with(|| self.renew()).clone()
        };
        renewal.await
    }

    pub fn refused(&self, token: &Token) {
        self.held().token.take_if(|(known, _)| known == token);
    }

    pub fn close(&self) {
        let mut held = self.held();
        held.closed = true;
        held.token = None;
    }

    pub(crate) async fn connect_ahead(&self) {
        let now = Instant::now();
        if matches!(&self.held().token, Some((_, until)) if now < *until) {
            return;
        }
        if let Some(broker) = self.broker() {
            connect_ahead(&self.0.http, broker, Endpoint::Token).await;
        }
    }

    pub(crate) fn http(&self) -> &HttpClients {
        &self.0.http
    }

    fn held(&self) -> MutexGuard<'_, Held> {
        self.0.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn renew(&self) -> Renewal {
        let access = self.clone();
        let (told, answer) = oneshot::channel();
        tokio::spawn(async move {
            let renewed = access.ask_broker().await;
            let mut held = access.held();
            held.renewal = None;
            let result = match renewed {
                Ok(_) if held.closed => Err(Problem::AuthenticationFailed.into()),
                Ok((token, until)) => {
                    held.token = Some((token.clone(), until));
                    held.refused = None;
                    Ok(token)
                }
                Err(failure) => {
                    if failure.problem == Problem::RateLimited
                        && let Some(wait) = failure
                            .evidence
                            .as_ref()
                            .and_then(|found| found.retry_after_ms)
                    {
                        let until = Instant::now() + Duration::from_millis(wait);
                        held.refused = Some((failure.clone(), until));
                    }
                    Err(failure)
                }
            };
            let _ = told.send(result);
        });
        let answered = async {
            answer
                .await
                .unwrap_or_else(|_| Err(Problem::AuthenticationFailed.into()))
        };
        (Box::pin(answered) as Pin<Box<dyn Future<Output = _> + Send>>).shared()
    }

    async fn ask_broker(&self) -> Result<(Token, Instant), RelayFailure> {
        let broker = self.broker().ok_or(Problem::AuthenticationFailed)?;
        let identity = self.0.installation.identity(&broker).await;
        let identity = identity.map_err(|failure| not_identified(&failure))?;
        if identity.algorithm() != "ml-dsa-44" {
            return Err(Problem::AuthenticationFailed.into());
        }
        let url = at(&broker, TOKEN_PATH);
        let (answer, asked) = match self.try_broker(&url, &identity).await {
            Ok((answer, _)) if (500..600).contains(&answer.status) => {
                sleep(TRIES_AGAIN_AFTER).await;
                self.try_broker(&url, &identity).await?
            }
            Err(failure) if failure.problem == Problem::Unreachable => {
                sleep(TRIES_AGAIN_AFTER).await;
                self.try_broker(&url, &identity).await?
            }
            answered => answered?,
        };
        let refused = |problem, category| {
            let evidence = Evidence::answered(Endpoint::Token, &answer, category);
            Err(RelayFailure::because(problem, evidence))
        };
        match answer.status {
            200 => {
                let read = answer.json.as_ref().and_then(read_token);
                let Some((token, remaining)) = read else {
                    let failure =
                        RelayFailure::unusable(Problem::InvalidResponse, Endpoint::Token, &answer);
                    return Err(failure.field("response_shape", "malformed_success"));
                };
                let ends = (asked + LASTS).min(Instant::now() + remaining);
                Ok((token, ends - RENEWED_BEFORE_END))
            }
            500..600 => refused(
                Problem::AuthenticationUnavailable,
                FailureCategory::Unavailable,
            ),
            status if proof_refused(status, answer.error()) => refused(
                Problem::AuthenticationFailed,
                FailureCategory::Authentication,
            ),
            _ => Err(RelayFailure::unusable(
                Problem::UnexpectedStatus,
                Endpoint::Token,
                &answer,
            )),
        }
    }

    async fn try_broker(
        &self,
        url: &Url,
        identity: &ManagedIdentity,
    ) -> Result<(Answer, Instant), RelayFailure> {
        let lost = |error| RelayFailure::unreachable(Endpoint::Token, error);
        let proof = signed(identity).ok_or(Problem::AuthenticationFailed)?;
        let line = self.0.http.first_party(url).map_err(lost)?;
        let asked = Instant::now();
        let asking = line.client.post(url.clone()).timeout(ANSWERS_WITHIN);
        let response = asking
            .header("content-type", "application/json")
            .body(proof.to_string())
            .send()
            .await
            .map_err(|error| lost(line.error(&error)))?;
        let headers = Answer {
            status: response.status().as_u16(),
            headers: response.headers().clone(),
            evidence: Default::default(),
            json: None,
        };
        let answer = Answer::read(response, MOST_READ).await;
        if headers.status == 429 {
            let (answer, cut) = match answer {
                Ok(answer) => (answer, None),
                Err(error) => (headers, Some(line.error(&error))),
            };
            let wait = answer.wait_ms();
            let mut evidence = match cut {
                Some(error) => RelayFailure::cut_short(Endpoint::Token, &answer, error)
                    .evidence
                    .map(|evidence| *evidence),
                None => None,
            }
            .unwrap_or_else(|| {
                Evidence::answered(Endpoint::Token, &answer, FailureCategory::RateLimit)
            });
            evidence.category = FailureCategory::RateLimit;
            evidence.retry_after_ms = Some(wait);
            return Err(RelayFailure::because(Problem::RateLimited, evidence));
        }
        let answer = answer.map_err(|error| {
            RelayFailure::cut_short(Endpoint::Token, &headers, line.error(&error))
        })?;
        match RelayFailure::page(Endpoint::Token, &answer) {
            Some(failure) => Err(failure),
            None => Ok((answer, asked)),
        }
    }
}

pub(crate) async fn connect_ahead(http: &HttpClients, origin: Url, endpoint: Endpoint) {
    let Ok(line) = http.first_party(&origin) else {
        return;
    };
    let asking = line.client.request(Method::HEAD, origin);
    let known = asking.timeout(ANSWERS_WITHIN).send().await;
    if let Err(error) = known {
        let reason = line.error(&error).reason();
        log::debug!("[Puri] {} not connected ahead: {reason}", endpoint.as_str());
    }
}

pub(crate) fn at(origin: &Url, path: &str) -> Url {
    let mut url = origin.clone();
    url.set_path(path);
    url
}

fn signed(identity: &ManagedIdentity) -> Option<Value> {
    let mut nonce = [0; 32];
    getrandom::fill(&mut nonce).ok()?;
    let nonce = URL_SAFE_NO_PAD.encode(nonce);
    let signed_at = format!("{:.3}", Timestamp::now());
    let app_version = env!("CARGO_PKG_VERSION");
    let signature = identity.sign(&Proof::PuriToken {
        app_version,
        signed_at: &signed_at,
        nonce: &nonce,
    });
    Some(json!({
        "installation_id": identity.installation_id(),
        "device_public_key": identity.public_key(),
        "app_version": app_version,
        "signed_at": signed_at,
        "nonce": nonce,
        "signature_alg": identity.algorithm(),
        "signature": signature,
    }))
}

fn read_token(answer: &Map<String, Value>) -> Option<(Token, Duration)> {
    let text = |name: &str| answer.get(name)?.as_str();
    let token = text("access_token")?;
    let expected = text("token_type")? == "Bearer"
        && answer.get("expires_in")?.as_u64()? == LASTS.as_secs()
        && !token.is_empty()
        && !token.contains(char::is_whitespace);
    let ends: Timestamp = text("expires_at")?.parse().ok().filter(|_| expected)?;
    let remaining = Duration::try_from(ends.duration_since(Timestamp::now())).ok()?;
    let token = Token(Arc::new(Secret::new(token)));
    (remaining > RENEWED_BEFORE_END).then_some((token, remaining))
}

fn proof_refused(status: u16, error: Option<&Map<String, Value>>) -> bool {
    let is = |name: &str, value: &str| {
        error
            .and_then(|error| error.get(name))
            .is_some_and(|found| found == value)
    };
    is("code", "invalid_request")
        && is("class", "security_fail")
        && (status == 401 && is("subcode", "puri_proof_invalid")
            || status == 409 && is("subcode", "installation_binding_mismatch"))
}

fn not_identified(failure: &Failure) -> RelayFailure {
    let mut evidence = Evidence {
        category: failure.category,
        fields: failure.fields.clone(),
        status: failure.status,
        retry_after_ms: failure.retry_after_ms,
    }
    .with("agent_endpoint", Endpoint::Token.as_str());
    let problem = match failure.code.as_str() {
        "rate_limited" => {
            return RelayFailure::because(Problem::RateLimited, evidence);
        }
        "installation_rotation_unavailable" => return Problem::AuthenticationUnavailable.into(),
        "installation_rotation_busy" => Problem::AuthenticationUnavailable,
        "edge_challenge" => Problem::EdgeChallenge,
        "unexpected_html" => Problem::UnexpectedHtml,
        "installation_rotation_network_failure" => {
            let kind = failure.fields.get("network_error_kind");
            let error = match kind.and_then(Value::as_str) {
                Some("proxy") => TransportError::Proxy,
                Some("tls") => TransportError::Tls,
                Some("timeout") => TransportError::Timeout,
                _ => TransportError::Network,
            };
            return RelayFailure::unreachable(Endpoint::Token, error);
        }
        _ => return Problem::AuthenticationFailed.into(),
    };
    evidence = evidence.with("agent_failure", &failure.code);
    RelayFailure::because(problem, evidence)
}
