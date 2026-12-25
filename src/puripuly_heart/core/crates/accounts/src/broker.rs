use std::time::Duration;

use puripuly_network::HttpClients;
use puripuly_network::first_party::Answer;
use puripuly_secrets::Secret;
use reqwest::header::CONTENT_TYPE;
use serde_json::{Map, Value, json};
use url::Url;

use crate::Source;
use crate::machine::{Acknowledged, Delivery, Exchanged, Issued, Receipt, Standing};
use crate::rejection::{Class, QqTrouble, Reached, Rejection, Stuck, text};
use crate::ticket::Ticket;

const TIMEOUT: Duration = Duration::from_secs(30);
const ISSUE_TIMEOUT: Duration = Duration::from_secs(60);
const LONGEST_ANSWER: usize = 65_536;
const LONGEST_USER: usize = 256;
const STATES: [&str; 11] = [
    "AUTHENTICATED",
    "ISSUE_READY",
    "CREATING",
    "CREATE_UNKNOWN",
    "RECONCILING",
    "CLEANUP_REQUIRED",
    "CLEAN",
    "RETRY_READY",
    "DELIVERY_PENDING",
    "ACTIVE",
    "FAILED",
];
const ACTIONS: [&str; 4] = [
    "wait",
    "retry_authorized",
    "acknowledge_delivery",
    "action_required",
];

pub struct Broker {
    clients: HttpClients,
    origin: Option<Url>,
}

pub struct Started {
    pub authorization_url: String,
    pub redirect_uri: String,
    pub expires_at: String,
    pub nonce: String,
    pub salt: String,
    pub salt_version: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Question {
    Status,
    Resume,
}

impl Question {
    fn path(self) -> &'static str {
        match self {
            Self::Status => "/v1/providers/openrouter/managed-operation/status",
            Self::Resume => "/v1/providers/openrouter/managed-operation/resume",
        }
    }

    fn operation(self) -> &'static str {
        match self {
            Self::Status => "managed_operation_status",
            Self::Resume => "managed_operation_resume",
        }
    }

    fn limit(self) -> Duration {
        match self {
            Self::Status => TIMEOUT,
            Self::Resume => ISSUE_TIMEOUT,
        }
    }
}

impl Broker {
    pub fn new(clients: HttpClients, origin: Option<Url>) -> Self {
        Self { clients, origin }
    }

    pub async fn start(&self, body: &Value) -> Result<Started, Rejection> {
        const OPERATION: &str = "discord_start";
        let answer = self
            .post(OPERATION, "/v1/auth/discord/start", TIMEOUT, body)
            .await?;
        read_start(&accepted(OPERATION, &answer)?)
            .ok_or_else(|| Rejection::malformed(OPERATION, &answer))
    }

    pub async fn issue(&self, body: &Value, ticket: &Ticket) -> (Issued, Option<Rejection>) {
        const OPERATION: &str = "discord_issue";
        let path = "/v1/providers/openrouter/discord/issue";
        match self.post(OPERATION, path, ISSUE_TIMEOUT, body).await {
            Ok(answer) => read_issue(&answer, ticket),
            Err(rejection) => discord_refusal(rejection),
        }
    }

    pub async fn assert_qq(&self, body: &Value, ticket: &Ticket) -> (Issued, Option<Rejection>) {
        let path = "/v1/auth/qq/assert";
        match self.post("qq_assert", path, ISSUE_TIMEOUT, body).await {
            Ok(answer) => read_assertion(&answer, ticket),
            Err(rejection) => qq_refusal(rejection),
        }
    }

    pub async fn ask(
        &self,
        question: Question,
        source: Source,
        ticket: &Ticket,
    ) -> (Option<Standing>, Option<Rejection>) {
        let body = json!({
            "operation_id": ticket.operation_id,
            "installation_id": ticket.installation_id,
            "resume_token": ticket.token.expose(),
        });
        let answer = self
            .post(
                question.operation(),
                question.path(),
                question.limit(),
                &body,
            )
            .await;
        match answer {
            Ok(answer) => read_standing(question, &answer, source, ticket),
            Err(rejection) => (Some(unanswered(&rejection)), Some(rejection)),
        }
    }

    pub async fn acknowledge(&self, receipt: &Receipt) -> (Acknowledged, Option<Rejection>) {
        const OPERATION: &str = "managed_key_delivery_ack";
        let body = json!({
            "delivery_id": receipt.delivery_id,
            "managed_credential_ref": receipt.reference,
            "delivery_ack_token": receipt.token.expose(),
        });
        let path = "/v1/providers/openrouter/managed-key-delivery/ack";
        match self.post(OPERATION, path, TIMEOUT, &body).await {
            Ok(answer) => read_acknowledgement(&answer),
            Err(rejection) => (Acknowledged::Later, Some(rejection)),
        }
    }

    pub async fn exchange(&self, body: &Value) -> Result<Exchanged, Rejection> {
        const OPERATION: &str = "issue";
        let path = "/v1/providers/openrouter/issue";
        read_exchange(&self.post(OPERATION, path, ISSUE_TIMEOUT, body).await?)
    }

    async fn post(
        &self,
        operation: &str,
        path: &str,
        limit: Duration,
        body: &Value,
    ) -> Result<Answer, Rejection> {
        let origin = self
            .origin
            .as_ref()
            .ok_or_else(|| Rejection::unavailable(operation))?;
        let party = self
            .clients
            .broker(origin)
            .map_err(|error| Rejection::transport(operation, error, false))?;
        let mut address = origin.clone();
        address.set_path(path);
        let failed = |error: reqwest::Error| {
            Rejection::transport(operation, party.error(&error), !error.is_connect())
        };
        let request = party
            .client
            .post(address)
            .header(CONTENT_TYPE, "application/json")
            .timeout(limit)
            .body(body.to_string());
        let response = request.send().await.map_err(failed)?;
        Answer::read(response, LONGEST_ANSWER).await.map_err(failed)
    }
}

fn accepted(operation: &str, answer: &Answer) -> Result<Map<String, Value>, Rejection> {
    if answer.status >= 400 {
        return Err(Rejection::read(operation, answer));
    }
    let fields = answer.json.clone();
    fields.ok_or_else(|| Rejection::malformed(operation, answer))
}

pub fn read_start(fields: &Map<String, Value>) -> Option<Started> {
    let owned = |name| text(fields, name).map(str::to_owned);
    let salt = fields.get("fingerprint_salt")?.as_object()?;
    salt.get("version")?.as_u64()?;
    Some(Started {
        authorization_url: owned("authorization_url")?,
        redirect_uri: owned("redirect_uri")?,
        expires_at: owned("oauth_session_expires_at")?,
        nonce: owned("issue_nonce")?,
        salt: text(salt, "salt")?.to_owned(),
        salt_version: fields.get("fingerprint_salt_version")?.as_i64()?,
    })
}

pub fn read_issue(answer: &Answer, ticket: &Ticket) -> (Issued, Option<Rejection>) {
    const OPERATION: &str = "discord_issue";
    let fields = match accepted(OPERATION, answer) {
        Ok(fields) => fields,
        Err(rejection) => return discord_refusal(rejection),
    };
    let malformed = || (Issued::Lost, Some(Rejection::malformed(OPERATION, answer)));
    if has_state(&fields) {
        let foreign = text(&fields, "operation_id")
            .filter(|id| *id != ticket.operation_id && Ticket::is_operation_id(id));
        let own = foreign.map_or_else(
            || ticket.clone(),
            |id| Ticket {
                operation_id: id.to_owned(),
                ..ticket.clone()
            },
        );
        let state = |issued| {
            let code = "discord_operation_state";
            let mut rejection = Rejection::coded(OPERATION, code, Class::Retryable, answer);
            rejection.stuck = stuck(&fields, foreign.is_some());
            (issued, Some(rejection))
        };
        return match standing(&fields, Source::Discord, &own) {
            Some(_) if foreign.is_some() => state(Issued::Refused { busy: false }),
            Some(_) => state(Issued::Failed),
            None => malformed(),
        };
    }
    if !concerns(&fields, Source::Discord, ticket) || text(&fields, "openrouter_api_key").is_none()
    {
        return malformed();
    }
    match delivery(&fields) {
        Some(delivery) => (Issued::Key(delivery), None),
        None if asks_acknowledgement(&fields) => malformed(),
        None => (
            Issued::Unusable,
            Some(Rejection::malformed(OPERATION, answer)),
        ),
    }
}

pub fn read_assertion(answer: &Answer, ticket: &Ticket) -> (Issued, Option<Rejection>) {
    const OPERATION: &str = "qq_assert";
    let fields = match accepted(OPERATION, answer) {
        Ok(fields) => fields,
        Err(rejection) => return qq_refusal(rejection),
    };
    let issued = matches!(text(&fields, "status"), Some("issued" | "delivery_pending"));
    let delivery = (issued
        && concerns(&fields, Source::Qq, ticket)
        && text(&fields, "qq_subject_ref").is_some())
    .then(|| delivery(&fields))
    .flatten();
    match delivery {
        Some(delivery) => (Issued::Key(delivery), None),
        None => {
            let code = if has_state(&fields) {
                "qq_operation_state"
            } else {
                "qq_malformed_success_payload"
            };
            let rejection = Rejection::coded(OPERATION, code, Class::Retryable, answer);
            (Issued::Failed, Some(rejection))
        }
    }
}

fn discord_refusal(rejection: Rejection) -> (Issued, Option<Rejection>) {
    let expired = rejection.is("discord_oauth_session_expired")
        || rejection.is("oauth_session_expired")
        || rejection.is("authorization_expired");
    let issued = if rejection.reached == Reached::NotSent {
        Issued::Unsent
    } else if rejection.is_before_a_key(Source::Discord) {
        Issued::Refused {
            busy: rejection.is_busy(),
        }
    } else if rejection.class == Class::Retryable && !expired {
        Issued::Lost
    } else {
        Issued::Failed
    };
    (issued, Some(rejection))
}

fn qq_refusal(rejection: Rejection) -> (Issued, Option<Rejection>) {
    let issued = if rejection.reached == Reached::NotSent {
        Issued::Unsent
    } else if rejection.is_before_a_key(Source::Qq) {
        Issued::Refused {
            busy: rejection.is_busy(),
        }
    } else if rejection.qq_trouble() == QqTrouble::BrokerUnavailable {
        Issued::Lost
    } else {
        Issued::Failed
    };
    (issued, Some(rejection))
}

fn unanswered(rejection: &Rejection) -> Standing {
    if rejection.is("authorization_expired") {
        Standing::Failed { expired: true }
    } else if rejection.class == Class::Retryable {
        Standing::Unanswered
    } else {
        Standing::Refused
    }
}

pub fn read_standing(
    question: Question,
    answer: &Answer,
    source: Source,
    ticket: &Ticket,
) -> (Option<Standing>, Option<Rejection>) {
    let operation = question.operation();
    let trusted = !matches!(answer.status, 401 | 403);
    let fields = answer.json.as_ref().filter(|_| trusted);
    let refused = || Rejection::read(operation, answer);
    if let Some(fields) = fields {
        if answer.status == 404 && text(fields, "code") == Some("invalid_request") {
            return (Some(Standing::Unknown), Some(refused()));
        }
        if answer.status < 400 || has_state(fields) {
            return match standing(fields, source, ticket) {
                Some(standing) => (Some(standing), None),
                None => {
                    let rejection = Rejection::malformed(operation, answer);
                    (Some(Standing::Unanswered), Some(rejection))
                }
            };
        }
    } else if answer.status < 400 {
        let rejection = Rejection::malformed(operation, answer);
        return (Some(Standing::Unanswered), Some(rejection));
    }
    let rejection = refused();
    let standing = unanswered(&rejection);
    let expired = matches!(standing, Standing::Failed { .. });
    if question == Question::Resume && !expired && rejection.is_before_a_key(source) {
        return (None, Some(rejection));
    }
    (Some(standing), Some(rejection))
}

pub fn read_acknowledgement(answer: &Answer) -> (Acknowledged, Option<Rejection>) {
    const OPERATION: &str = "managed_key_delivery_ack";
    let fields = match accepted(OPERATION, answer) {
        Ok(fields) => fields,
        Err(rejection) => {
            let void = rejection.class != Class::Retryable
                && rejection.code != "trial_unavailable"
                && matches!(
                    rejection.subcode.as_deref(),
                    Some(
                        "delivery_ack_invalid" | "delivery_ack_expired" | "delivery_ack_mismatched"
                    )
                );
            let answer = if void {
                Acknowledged::Void
            } else {
                Acknowledged::Later
            };
            return (answer, Some(rejection));
        }
    };
    let acknowledged = fields.get("ok") == Some(&Value::Bool(true))
        && matches!(
            text(&fields, "status"),
            Some("acknowledged" | "already_acknowledged")
        );
    if acknowledged {
        (Acknowledged::Yes, None)
    } else {
        let rejection = Rejection::malformed(OPERATION, answer);
        (Acknowledged::Later, Some(rejection))
    }
}

pub fn read_exchange(answer: &Answer) -> Result<Exchanged, Rejection> {
    const OPERATION: &str = "issue";
    let fields = accepted(OPERATION, answer)?;
    if asks_acknowledgement(&fields) {
        let code = "managed_delivery_protocol_mismatch";
        return Err(Rejection::coded(OPERATION, code, Class::Terminal, answer));
    }
    let owned = |name| text(&fields, name).map(str::to_owned);
    let key = text(&fields, "openrouter_api_key")
        .ok_or_else(|| Rejection::malformed(OPERATION, answer))?;
    Ok(Exchanged {
        key: key.to_owned().into(),
        reference: owned("managed_credential_ref"),
        expires_at: owned("expires_at"),
        user: user(&fields),
    })
}

fn stuck(fields: &Map<String, Value>, foreign: bool) -> Option<Stuck> {
    if text(fields, "failure_reason") == Some("authorization_expired") {
        return Some(Stuck::Expired);
    }
    let state = text(fields, "state");
    let stopped = state == Some("FAILED")
        || text(fields, "client_action") == Some("action_required")
        || foreign && matches!(state, Some("ACTIVE" | "DELIVERY_PENDING"));
    stopped.then_some(Stuck::Stopped)
}

fn asks_acknowledgement(fields: &Map<String, Value>) -> bool {
    fields.get("delivery_ack_required") == Some(&Value::Bool(true))
}

fn has_state(fields: &Map<String, Value>) -> bool {
    ["state", "client_action"]
        .iter()
        .all(|name| fields.get(*name).is_some_and(|value| !value.is_null()))
}

fn concerns(fields: &Map<String, Value>, source: Source, ticket: &Ticket) -> bool {
    let echoes = |name: &str, expected: &str| {
        let echoed = fields.get(name).filter(|value| !value.is_null());
        echoed.is_none_or(|echoed| echoed == expected)
    };
    echoes("operation_id", &ticket.operation_id)
        && echoes("installation_id", &ticket.installation_id)
        && echoes("issue_source", source.as_str())
}

fn standing(fields: &Map<String, Value>, source: Source, ticket: &Ticket) -> Option<Standing> {
    if !concerns(fields, source, ticket) {
        return None;
    }
    if text(fields, "code") == Some("authorization_expired") {
        return Some(Standing::Failed { expired: true });
    }
    if !has_state(fields) {
        return delivery(fields).map(Standing::Delivered);
    }
    let state = text(fields, "state").filter(|state| STATES.contains(state))?;
    let action = text(fields, "client_action").filter(|action| ACTIONS.contains(action))?;
    let attempted = match fields.get("attempts") {
        None | Some(Value::Null) => None,
        Some(Value::Array(attempts)) => match attempts.last() {
            None | Some(Value::Null) => None,
            Some(attempt) => text(attempt.as_object()?, "managed_credential_ref"),
        },
        Some(_) => return None,
    };
    let named = text(fields, "managed_credential_ref");
    if let (Some(attempted), Some(named)) = (attempted, named)
        && attempted != named
    {
        return None;
    }
    let delivered = match fields.get("delivery") {
        None | Some(Value::Null) => None,
        Some(delivery) => text(delivery.as_object()?, "delivery_id"),
    };
    let delivery_id = text(fields, "delivery_id");
    if delivered.is_some() && delivery_id.is_some() && delivered != delivery_id {
        return None;
    }
    let reference = named.or(attempted).unwrap_or_default().to_owned();
    if state == "FAILED" {
        let expired = text(fields, "failure_reason") == Some("authorization_expired");
        return Some(Standing::Failed { expired });
    }
    if action == "action_required" || text(fields, "code") == Some("resume_issuance_unavailable") {
        return Some(Standing::Refused);
    }
    if let Some(delivery) = delivery(fields) {
        return Some(Standing::Delivered(delivery));
    }
    Some(match (state, action) {
        ("ACTIVE", _) => Standing::Active { reference },
        ("DELIVERY_PENDING", _) | (_, "acknowledge_delivery") => Standing::Deliverable {
            delivery_id: delivered.or(delivery_id).unwrap_or_default().to_owned(),
            reference,
        },
        (_, "retry_authorized") | ("AUTHENTICATED" | "ISSUE_READY", "wait") => Standing::Ready {
            again: state == "RETRY_READY",
        },
        _ => Standing::Waiting,
    })
}

fn delivery(fields: &Map<String, Value>) -> Option<Delivery> {
    if !asks_acknowledgement(fields) {
        return None;
    }
    let owned = |name| text(fields, name).map(str::to_owned);
    let secret = |name| owned(name).map(Secret::from);
    Some(Delivery {
        key: secret("openrouter_api_key")?,
        reference: owned("managed_credential_ref")?,
        expires_at: owned("expires_at"),
        user: user(fields),
        id: owned("delivery_id")?,
        ack_token: secret("delivery_ack_token")?,
        ack_expires_at: owned("delivery_ack_expires_at"),
    })
}

fn user(fields: &Map<String, Value>) -> Option<String> {
    let user = text(fields, "openrouter_user_id")?;
    (user.chars().count() <= LONGEST_USER).then(|| user.to_owned())
}
