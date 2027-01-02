use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use puripuly_accounts::Source;
use puripuly_base::Failure;
use puripuly_network::{HttpClients, TransportError, proxy_for};
use puripuly_secrets::{Secret, SecretStore, names};
use puripuly_settings::{
    CheckOutcome, Connection, LANGUAGES, LlmProvider, ManagedConnection, Settings, Verification,
    VerifiedProvider, llm_provider,
};
use reqwest::{Client, Response, StatusCode, Url};
use serde_json::{Map, Value, json};
use tokio::sync::watch;
use tokio::time::{Instant, timeout_at};

use crate::answer::{self, Answered};
use crate::journal::Trial;
use crate::local::{self, Slot};
use crate::plan::{Decision, Reason, Verdict, Wanted, valid_transcript};
use crate::questions::{self, Service};

const BUDGET: Duration = Duration::from_millis(3_500);
const OPENROUTER_BEFORE_GEMINI: Duration = Duration::from_millis(2_200);
const LONGEST_ANSWER: usize = 1 << 20;
const DECIDER: &str = "perplexity/pplx-decider-v1.3:free";
const GEMINI: &str = "gemini-decision-2";
const NETWORK: &str = "check_network_configuration";
const REFUSALS: [&str; 4] = [
    "safety",
    "prohibited_content",
    "blocklist",
    "content_blocked",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrialKey {
    pub key: Secret,
    pub user: Option<String>,
}

pub type TrialKeysRead = Pin<Box<dyn Future<Output = Result<Option<TrialKey>, Failure>> + Send>>;

pub trait TrialKeys: Send + Sync + 'static {
    fn read(&self, settings: &Settings, account: Source) -> TrialKeysRead;
}

#[derive(Clone, Debug)]
pub struct Addresses {
    pub openrouter: Url,
    pub gemini: Url,
}

impl Default for Addresses {
    fn default() -> Self {
        let url = |text| Url::parse(text).expect("the addresses are fixed");
        Self {
            openrouter: url("https://openrouter.ai/api/alpha/decisions"),
            gemini: url("https://generativelanguage.googleapis.com/v1beta/decisions"),
        }
    }
}

pub type Tried<'a> = &'a (dyn Fn(Trial) + Sync);

pub struct Decider {
    pub settings: watch::Receiver<Arc<Settings>>,
    pub secrets: SecretStore,
    pub trial_keys: Arc<dyn TrialKeys>,
    pub http: HttpClients,
    pub addresses: Addresses,
}

impl Service {
    fn route(self) -> &'static str {
        match self {
            Self::OpenRouter => "openrouter_decider",
            Self::Gemini => "gemini_decision",
        }
    }
}

enum Stop {
    Rejected(&'static str),
    Unavailable(&'static str),
    Skipped,
}

const LATER: Stop = Stop::Unavailable("temporary_provider_failure");

pub fn slots(settings: &Settings) -> Vec<Slot> {
    let slots = &settings.intent.presets.slots;
    let targets: Vec<_> = slots
        .iter()
        .map(|slot| {
            let saved = slot.configuration.as_ref()?;
            let target = &saved.languages().target_language;
            let mut known = LANGUAGES.iter();
            known
                .find(|language| language.code == target)
                .map(|language| language.code)
        })
        .collect();
    slots
        .iter()
        .zip(&targets)
        .map(|(slot, target)| {
            let alone = targets.iter().filter(|other| *other == target).count() == 1;
            Slot {
                slot: slot.slot,
                alias: slot.alias.clone(),
                revision: slot.revision,
                language: target.filter(|_| slot.alias.is_empty() && alone),
            }
        })
        .collect()
}

fn unavailable(route: Option<&'static str>, reason: &'static str) -> Decision {
    Decision {
        verdict: Verdict::Unavailable(Reason::Borrowed(reason)),
        route,
    }
}

fn rejected(route: Option<&'static str>, reason: &'static str) -> Decision {
    Decision {
        verdict: Verdict::Rejected(Reason::Borrowed(reason)),
        route,
    }
}

fn accepted(route: &'static str, wanted: Wanted) -> Decision {
    Decision {
        verdict: Verdict::Accepted(wanted),
        route: Some(route),
    }
}

impl Decider {
    pub async fn decide(&self, transcript: Arc<str>, tried: Tried<'_>) -> Decision {
        let end = Instant::now() + BUDGET;
        if !valid_transcript(&transcript) {
            return rejected(None, "invalid_transcript");
        }
        let settings = self.settings.borrow().clone();
        let slots = Arc::new(slots(&settings));
        let understood = {
            let (transcript, slots) = (transcript.clone(), slots.clone());
            local::with_rules(move || local::interpret(&transcript, &slots)).await
        };
        match understood {
            Ok(Ok(Some(wanted))) => return accepted("local", wanted),
            Ok(Ok(None)) => {}
            Ok(Err(reason)) => return rejected(Some("local"), reason),
            Err(_) => return unavailable(None, "classifier_failed"),
        }
        let decision = self
            .ask_services(&settings, &transcript, &slots, end, tried)
            .await;
        if Instant::now() >= end {
            return unavailable(decision.route, "deadline");
        }
        decision
    }

    async fn ask_services(
        &self,
        settings: &Arc<Settings>,
        transcript: &str,
        slots: &[Slot],
        end: Instant,
        tried: Tried<'_>,
    ) -> Decision {
        let gemini = verified(settings, VerifiedProvider::Gemini, names::GEMINI).is_some();
        let services: &[_] = if gemini {
            &[Service::OpenRouter, Service::Gemini]
        } else {
            &[Service::OpenRouter]
        };
        let mut last = unavailable(None, "connect_voice_classifier");
        for service in services {
            let route = service.route();
            let began = Instant::now();
            let until = match service {
                Service::OpenRouter if gemini => end.min(began + OPENROUTER_BEFORE_GEMINI),
                _ => end,
            };
            let mut answers = String::new();
            let asking = self.ask(*service, settings, transcript, slots, &mut answers);
            let asked = timeout_at(until, asking).await;
            tried(Trial {
                route,
                outcome: match &asked {
                    Ok(Ok(_)) => "accepted",
                    Ok(Err(Stop::Rejected(reason) | Stop::Unavailable(reason))) => reason,
                    Ok(Err(Stop::Skipped)) => "no_key",
                    Err(_) => "route_timeout",
                },
                took_ms: (began.elapsed().as_secs_f64() * 1000.0).round() as u64,
                answers,
            });
            last = match asked {
                Ok(Ok(wanted)) => return accepted(route, wanted),
                Ok(Err(Stop::Rejected(reason))) => return rejected(Some(route), reason),
                Ok(Err(Stop::Unavailable(reason))) => unavailable(Some(route), reason),
                Ok(Err(Stop::Skipped)) => continue,
                Err(_) => unavailable(Some(route), "route_timeout"),
            };
        }
        last
    }

    async fn ask(
        &self,
        service: Service,
        settings: &Arc<Settings>,
        transcript: &str,
        slots: &[Slot],
        answers: &mut String,
    ) -> Result<Wanted, Stop> {
        let key = match service {
            Service::OpenRouter => self.openrouter_key(settings).await?,
            Service::Gemini => self.gemini_key(settings).await?,
        };
        self.still(settings)?;
        let TrialKey { key, user } = key.ok_or(Stop::Skipped)?;
        let asked = questions::ask(service, transcript, slots);
        let client = self.http.outside();
        let client = client.map_err(|_| Stop::Unavailable(NETWORK))?;
        let content = match service {
            Service::OpenRouter => {
                let body = openrouter_body(&asked.state, &asked.questions, user.as_deref());
                let request = client
                    .post(self.addresses.openrouter.clone())
                    .bearer_auth(key.expose())
                    .header("http-referer", "https://puripulyheart.salee.sarl")
                    .header("x-openrouter-title", "PuriPuly-heart");
                let answer = post(client, request.json(&body), &self.addresses.openrouter).await?;
                match answer.status() {
                    StatusCode::OK => read(answer).await?,
                    StatusCode::PAYMENT_REQUIRED | StatusCode::NOT_FOUND | StatusCode::GONE => {
                        return Err(Stop::Unavailable("free_route_unavailable"));
                    }
                    _ => return Err(Stop::Unavailable("check_classifier_access")),
                }
            }
            Service::Gemini => {
                let body = gemini_body(&asked.state, &asked.questions);
                let request = client
                    .post(self.addresses.gemini.clone())
                    .header("x-goog-api-key", key.expose());
                let answer = post(client, request.json(&body), &self.addresses.gemini).await?;
                match answer.status() {
                    StatusCode::OK => read(answer).await?,
                    StatusCode::BAD_REQUEST if refused(&read(answer).await?) => {
                        return Err(Stop::Rejected("provider_refusal"));
                    }
                    _ => return Err(Stop::Unavailable("check_classifier_access")),
                }
            }
        };
        let answered =
            answer::read(service, &content, &asked.questions).map_err(
                |answered| match answered {
                    Answered::Rejected(reason) => Stop::Rejected(reason),
                    Answered::Unverified(reason) => Stop::Unavailable(reason),
                },
            )?;
        *answers = questions::summary(&answered);
        let wanted = questions::decode(transcript, slots, &answered).map_err(Stop::Rejected)?;
        self.still(settings)?;
        Ok(wanted)
    }

    fn still(&self, settings: &Arc<Settings>) -> Result<(), Stop> {
        let now = self.settings.borrow().clone();
        if used(settings) == used(&now) {
            Ok(())
        } else {
            Err(Stop::Unavailable("settings_changed"))
        }
    }

    async fn own_key(
        &self,
        settings: &Settings,
        provider: VerifiedProvider,
        name: &'static str,
    ) -> Result<Option<TrialKey>, Stop> {
        let Some(fingerprint) = verified(settings, provider, name) else {
            return Ok(None);
        };
        let key = self.secrets.usable(name).await.map_err(unreadable)?;
        Ok(key
            .filter(|key| key.fingerprint() == fingerprint)
            .map(|key| TrialKey { key, user: None }))
    }

    async fn gemini_key(&self, settings: &Settings) -> Result<Option<TrialKey>, Stop> {
        self.own_key(settings, VerifiedProvider::Gemini, names::GEMINI)
            .await
    }

    async fn openrouter_key(&self, settings: &Settings) -> Result<Option<TrialKey>, Stop> {
        let translation = &settings.intent.translation;
        let provider = llm_provider(&translation.model, &translation.connection);
        let own = || self.own_key(settings, VerifiedProvider::Openrouter, names::OPENROUTER);
        if provider == Some(LlmProvider::Openrouter) {
            return match translation.connection {
                Connection::Managed => self.trial_key(settings, Source::Discord).await,
                Connection::ManagedChina => self.trial_key(settings, Source::Qq).await,
                _ => own().await,
            };
        }
        let own = own().await?;
        let mut trial = self.trial_key(settings, Source::Discord).await?;
        if trial.is_none() {
            trial = self.trial_key(settings, Source::Qq).await?;
        }
        match (trial, own) {
            (Some(_), Some(_)) => Err(Stop::Unavailable("ambiguous_openrouter_account")),
            (trial, own) => Ok(trial.or(own)),
        }
    }

    async fn trial_key(
        &self,
        settings: &Settings,
        account: Source,
    ) -> Result<Option<TrialKey>, Stop> {
        if !settled(&settings.state.managed_connection, account) {
            return Ok(None);
        }
        let reading = self.trial_keys.read(settings, account);
        reading.await.map_err(unreadable)
    }
}

fn used(settings: &Settings) -> impl PartialEq + '_ {
    let translation = &settings.intent.translation;
    let connection = &settings.state.managed_connection;
    (
        &settings.intent.presets,
        (&translation.model, &translation.connection),
        verified(settings, VerifiedProvider::Openrouter, names::OPENROUTER),
        verified(settings, VerifiedProvider::Gemini, names::GEMINI),
        [Source::Discord, Source::Qq].map(|account| settled(connection, account)),
    )
}

fn unreadable(_: Failure) -> Stop {
    Stop::Unavailable("check_credential_storage")
}

fn settled(connection: &ManagedConnection, account: Source) -> bool {
    let (source, name) = (account.claim(), account.as_str());
    let expired = connection
        .active_managed_expires_at
        .as_ref()
        .is_some_and(|at| {
            at.parse::<Timestamp>()
                .map_or(true, |at| at <= Timestamp::now())
        });
    let claimed_elsewhere = connection
        .local_managed_claim_sources
        .iter()
        .any(|claimed| *claimed != source);
    let operation = connection.pending_managed_operation_id.as_deref();
    let operation_source = connection.pending_managed_operation_source.as_deref();
    let pending = operation.is_some_and(|id| !id.is_empty())
        && operation_source.is_none_or(|by| by == name)
        || connection.pending_delivery_ack_source.as_deref() == Some(name);
    !expired && !claimed_elsewhere && !pending
}

fn verified<'a>(settings: &'a Settings, provider: VerifiedProvider, name: &str) -> Option<&'a str> {
    match settings.state.provider_verification.get(provider) {
        Verification::Checked(evidence)
            if evidence.outcome == CheckOutcome::Verified
                && evidence.provider == provider.as_str()
                && evidence.secret_key == name =>
        {
            evidence.secret_fingerprint.as_deref()
        }
        _ => None,
    }
}

pub fn openrouter_body(state: &str, questions: &Map<String, Value>, user: Option<&str>) -> Value {
    let mut body = json!({
        "model": DECIDER,
        "provider": {"only": ["perplexity"], "allow_fallbacks": false},
        "state": state,
        "questions": questions,
    });
    if let Some(user) = user.filter(|user| !user.is_empty()) {
        body["user"] = user.into();
    }
    body
}

pub fn gemini_body(state: &str, questions: &Map<String, Value>) -> Value {
    json!({"model": GEMINI, "input": state, "questions": questions})
}

async fn post(
    client: &Client,
    request: reqwest::RequestBuilder,
    address: &Url,
) -> Result<Response, Stop> {
    let request = request.build().map_err(|_| Stop::Unavailable(NETWORK))?;
    let answer = client.execute(request).await.map_err(|error| {
        let proxied = proxy_for(address).is_ok_and(|proxy| proxy.is_some());
        unreached(&error, proxied)
    })?;
    let status = answer.status();
    let later = matches!(
        status,
        StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS
    ) || status.is_server_error() && status != StatusCode::NOT_IMPLEMENTED;
    if later { Err(LATER) } else { Ok(answer) }
}

fn unreached(error: &reqwest::Error, proxied: bool) -> Stop {
    match TransportError::of(error, proxied) {
        TransportError::Timeout | TransportError::Network => LATER,
        _ => Stop::Unavailable(NETWORK),
    }
}

async fn read(mut answer: Response) -> Result<Vec<u8>, Stop> {
    let mut content = Vec::new();
    while let Some(more) = answer.chunk().await.map_err(|_| LATER)? {
        if content.len() + more.len() > LONGEST_ANSWER {
            return Err(Stop::Rejected("invalid_json"));
        }
        content.extend_from_slice(&more);
    }
    Ok(content)
}

fn refused(content: &[u8]) -> bool {
    serde_json::from_slice::<Value>(content).is_ok_and(|answer| {
        answer["error"]["code"]
            .as_str()
            .is_some_and(|code| REFUSALS.contains(&code))
    })
}
