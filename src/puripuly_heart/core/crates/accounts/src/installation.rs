use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use puripuly_base::{Failure, FailureCategory};
use puripuly_network::first_party::{Answer, Shape, first_party_origin};
use puripuly_network::{HttpClients, TransportError};
use puripuly_secrets::{ManagedIdentity, Rotation, RotationRequest, SavedIdentity, names};
use puripuly_settings::{ClaimSource, ManagedConnection};
use reqwest::header::{ACCEPT_ENCODING, CONTENT_TYPE};
use serde_json::Value;
use tokio::sync::{Mutex, OwnedMutexGuard, watch};
use url::Url;

use crate::machine::{Kept, Reading};
use crate::saved::{Saved, stopped};
use crate::{Configuration, Source};

const COMPONENT: &str = "installation_auth";
const OPERATION: &str = "installation_rotation";
const TIMEOUT: Duration = Duration::from_secs(10);
const LONGEST_ANSWER: usize = 4096;
const BUSY: &str = "installation_rotation_busy";
const UNAVAILABLE: &str = "installation_rotation_unavailable";
const REQUIRED: &str = "installation_rotation_required";
const FAILED: &str = "installation_rotation_failed";

#[derive(Clone)]
pub struct Installation(Arc<Shared>);

pub(crate) type Turn = OwnedMutexGuard<Option<Wait>>;

struct Shared {
    saved: Saved,
    clients: HttpClients,
    configuration: watch::Sender<Configuration>,
    loopback: bool,
    turn: Arc<Mutex<Option<Wait>>>,
}

pub(crate) struct Wait {
    origin: Url,
    until: Instant,
    failure: Failure,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rotated {
    Committed,
    Unregistered,
    ReplacementBound,
    LegacyBusy,
}

enum Attempt {
    Unknown,
    Refused(Failure),
}

impl Installation {
    pub(crate) fn new(
        saved: Saved,
        clients: HttpClients,
        configuration: watch::Sender<Configuration>,
        loopback: bool,
    ) -> Self {
        Self(Arc::new(Shared {
            saved,
            clients,
            configuration,
            loopback,
            turn: Arc::default(),
        }))
    }

    pub async fn local_id(&self) -> Result<String, Failure> {
        let shared = Arc::clone(&self.0);
        let work = tokio::spawn(async move {
            let _turn = shared.turn.lock().await;
            let identity = shared.local().await?;
            Ok(identity.installation_id().to_owned())
        });
        work.await.unwrap_or_else(|_| Err(stopped()))
    }

    pub async fn identity(&self, origin: &str) -> Result<Arc<ManagedIdentity>, Failure> {
        let shared = Arc::clone(&self.0);
        let origin = first_party_origin(origin, shared.loopback);
        let work = tokio::spawn(async move {
            let mut turn = shared.turn.lock().await;
            shared.prepare(origin, None, &mut turn).await.map(Arc::new)
        });
        work.await.unwrap_or_else(|_| Err(stopped()))
    }

    pub(crate) async fn for_release(
        &self,
        token: &str,
    ) -> Result<(Turn, ManagedIdentity), Failure> {
        let mut turn = Arc::clone(&self.0.turn).lock_owned().await;
        let identity = self
            .0
            .prepare(self.origin(), Some(token), &mut turn)
            .await?;
        Ok((turn, identity))
    }

    pub(crate) fn origin(&self) -> Option<Url> {
        first_party_origin(&self.0.configuration.borrow().broker, self.0.loopback)
    }
}

impl Shared {
    async fn local(&self) -> Result<ManagedIdentity, Failure> {
        let connection = self.saved.connection();
        let identity = self
            .saved
            .secrets()
            .create_identity(saved_identity(&connection))
            .await?;
        if connection.installation_id != identity.installation_id() {
            let id = identity.installation_id().to_owned();
            self.saved
                .change(|saved| saved.installation_id = id)
                .await?;
        }
        Ok(identity)
    }

    async fn prepare(
        &self,
        origin: Option<Url>,
        release_token: Option<&str>,
        wait: &mut Option<Wait>,
    ) -> Result<ManagedIdentity, Failure> {
        let active = self.local().await?;
        let configured = first_party_origin(&self.configuration.borrow().broker, self.loopback);
        let origin = origin.filter(|origin| configured.as_ref() == Some(origin));
        let required = || failure(REQUIRED, FailureCategory::Authorization);
        let Some(origin) = origin else {
            return match active.algorithm() {
                "ed25519" => Err(required()),
                _ => Ok(active),
            };
        };
        let saved = saved_identity(&self.saved.connection());
        let secrets = self.saved.secrets();
        let scope = origin.as_str().trim_end_matches('/');
        let Some(rotation) = secrets.begin_rotation(saved.clone(), scope).await? else {
            return Ok(active);
        };
        if let Some(limited) = wait.as_ref().filter(|wait| wait.origin == origin) {
            let left = limited.until.saturating_duration_since(Instant::now());
            if !left.is_zero() {
                let mut failure = limited.failure.clone();
                failure.retry_after_ms =
                    Some(u64::try_from(left.as_micros().div_ceil(1000)).unwrap_or(u64::MAX));
                return Err(failure);
            }
            *wait = None;
        }
        let rotated = match self.rotate(&origin, &rotation).await {
            Ok(rotated) => rotated,
            Err(failure) => {
                if let Some(ms) = failure.retry_after_ms {
                    *wait = Some(Wait {
                        origin,
                        until: Instant::now() + Duration::from_millis(ms),
                        failure: failure.clone(),
                    });
                }
                return Err(failure);
            }
        };
        let provisional = match rotated {
            Rotated::Committed => None,
            Rotated::LegacyBusy => {
                let retained = self.saved.connection().release_token;
                return rotation
                    .into_legacy()
                    .filter(|_| release_token.is_some() && retained.as_deref() == release_token)
                    .ok_or_else(|| failure(BUSY, FailureCategory::Unavailable));
            }
            Rotated::Unregistered if self.owns_a_key().await? => {
                return Err(failure(FAILED, FailureCategory::Provider));
            }
            Rotated::Unregistered | Rotated::ReplacementBound => Some(scope),
        };
        secrets.finish_rotation(saved, rotation, provisional).await
    }

    async fn rotate(&self, origin: &Url, rotation: &Rotation) -> Result<Rotated, Failure> {
        let mut address = origin.clone();
        address.set_path("/v1/installation/rotate");
        for _ in 0..2 {
            let mut nonce = [0; 32];
            getrandom::fill(&mut nonce).map_err(|_| failure(FAILED, FailureCategory::Internal))?;
            let request = rotation.request(&URL_SAFE_NO_PAD.encode(nonce), &now());
            match self.ask(&address, &request).await {
                Ok(rotated) => return Ok(rotated),
                Err(Attempt::Refused(failure)) => return Err(failure),
                Err(Attempt::Unknown) => {}
            }
        }
        Err(failure(UNAVAILABLE, FailureCategory::Unavailable))
    }

    async fn ask(&self, address: &Url, request: &RotationRequest) -> Result<Rotated, Attempt> {
        let refused = |error: TransportError| {
            let category = match error {
                TransportError::Timeout => FailureCategory::Timeout,
                TransportError::Misconfigured(_) => FailureCategory::Configuration,
                _ => FailureCategory::Connectivity,
            };
            let failure = failure("installation_rotation_network_failure", category);
            Attempt::Refused(failure.with("network_error_kind", error.reason()))
        };
        let party = self.clients.first_party(address).map_err(refused)?;
        let failed = |error: reqwest::Error| match party.error(&error) {
            TransportError::Timeout => Attempt::Unknown,
            TransportError::Network if !error.is_connect() => Attempt::Unknown,
            error => refused(error),
        };
        let body = serde_json::to_string(request).expect("a rotation request is plain text");
        let response = party
            .client
            .post(address.clone())
            .header(ACCEPT_ENCODING, "identity")
            .timeout(TIMEOUT)
            .header(CONTENT_TYPE, "application/json")
            .body(body)
            .send()
            .await
            .map_err(failed)?;
        let answer = Answer::read(response, LONGEST_ANSWER)
            .await
            .map_err(failed)?;
        read_rotation(&answer, request)
    }

    async fn owns_a_key(&self) -> Result<bool, Failure> {
        let saved = self.saved.connection();
        if has_traces_of_discord(&saved) {
            return Ok(true);
        }
        for name in [
            names::OPENROUTER_MANAGED,
            names::OPENROUTER_MANAGED_BINDING,
            names::OPENROUTER_MANAGED_USER,
            names::OPENROUTER_MANAGED_USER_INSTALLATION,
        ] {
            if self.saved.secrets().get(name).await?.is_some() {
                return Ok(true);
            }
        }
        let active = saved.active_managed_credential_ref.is_some()
            || saved.active_managed_expires_at.is_some()
            || saved.founder_letter_seen_credential_ref.is_some();
        if !active || !saved.local_managed_claim_sources.is_empty() {
            return Ok(false);
        }
        let (kept, _) = self.saved.read().await;
        Ok(!is_acknowledged_qq(&kept))
    }
}

fn is_acknowledged_qq(kept: &Kept) -> bool {
    let saved = &kept.saved;
    let seen = &saved.founder_letter_seen_credential_ref;
    saved.active_managed_credential_ref.is_some()
        && saved.pending_delivery_ack_source.is_none()
        && saved.pending_managed_operation_id.is_none()
        && (seen.is_none() || *seen == saved.active_managed_credential_ref)
        && kept.slot(Source::Qq).binding != Reading::Missing
        && kept.usable(Source::Qq) == Reading::Found(())
}

fn has_traces_of_discord(saved: &ManagedConnection) -> bool {
    let claims = &saved.local_managed_claim_sources;
    let qq = |source: &Option<String>| source.as_deref() == Some(Source::Qq.as_str());
    claims.contains(&ClaimSource::Discord)
        || saved.release_token.is_some()
        || saved.release_token_expires_at.is_some()
        || saved.verified_hardware_hash.is_some()
        || saved.verified_hardware_hash_salt_version.is_some()
        || !qq(&saved.pending_delivery_ack_source)
            && (saved.pending_delivery_ack_source.is_some()
                || saved.pending_delivery_ack_delivery_id.is_some()
                || saved.pending_delivery_ack_managed_credential_ref.is_some()
                || saved.pending_delivery_ack_expires_at.is_some())
        || !qq(&saved.pending_managed_operation_source)
            && (saved.pending_managed_operation_source.is_some()
                || saved.pending_managed_operation_id.is_some()
                || saved.pending_managed_operation_installation_id.is_some()
                || saved.pending_managed_operation_state.is_some())
}

fn saved_identity(saved: &ManagedConnection) -> SavedIdentity {
    let without = ManagedConnection {
        installation_id: String::new(),
        pending_managed_operation_installation_id: None,
        ..saved.clone()
    };
    SavedIdentity {
        installation_id: saved.installation_id.clone(),
        pending_installation_id: saved.pending_managed_operation_installation_id.clone(),
        other_traces: saved.pending_managed_operation_installation_id.is_some()
            || without != ManagedConnection::default(),
    }
}

fn read_rotation(answer: &Answer, request: &RotationRequest) -> Result<Rotated, Attempt> {
    let refused = |code, category| {
        let mut failure = failure(code, category);
        failure.status = Some(answer.status);
        if let Some(ray) = &answer.evidence.ray {
            failure = failure.with("cf_ray", ray.as_str());
        }
        if answer.status == 429 {
            failure.retry_after_ms = Some(answer.wait_ms());
        }
        Attempt::Refused(failure)
    };
    if answer.status == 429 {
        return Err(refused("rate_limited", FailureCategory::RateLimit));
    }
    if let Some(shape) = answer.evidence.shape {
        let code = match shape {
            Shape::EdgeChallenge => "edge_challenge",
            Shape::Html => "unexpected_html",
        };
        return Err(refused(code, FailureCategory::Provider));
    }
    if matches!(answer.status, 500 | 502 | 503 | 504) {
        return Err(Attempt::Unknown);
    }
    let wrong = || refused(FAILED, FailureCategory::Provider);
    let fields = answer.json.as_ref().filter(|_| answer.status == 200);
    let fields = fields.ok_or_else(wrong)?;
    let own = [
        ("installation_id", &request.installation_id),
        ("device_public_key", &request.new_public_key),
        ("operation_id", &request.operation_id),
    ]
    .into_iter()
    .all(|(name, expected)| fields.get(name).is_some_and(|value| value == expected));
    let rotated = match fields.get("status").and_then(Value::as_str) {
        Some("committed") => Rotated::Committed,
        Some("unregistered") => Rotated::Unregistered,
        Some("replacement_bound") => Rotated::ReplacementBound,
        Some("legacy_busy") => Rotated::LegacyBusy,
        _ => return Err(wrong()),
    };
    (own && fields.len() == 4)
        .then_some(rotated)
        .ok_or_else(wrong)
}

pub(crate) fn now() -> String {
    let now = jiff::Timestamp::try_from(SystemTime::now()).unwrap_or_default();
    format!("{now:.3}")
}

fn failure(code: &str, category: FailureCategory) -> Failure {
    Failure::new(COMPONENT, OPERATION, code, category)
}

#[cfg(test)]
mod tests;
