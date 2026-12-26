use std::time::Duration;

use jsonwebtoken::{Algorithm, DecodingKey, Validation, decode, decode_header};
use puripuly_base::{Failure, FailureCategory};
use puripuly_network::{Answer, HttpClients, TransportError};
use puripuly_secrets::Secret;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::failure::{self, Phase};
use super::session::{Account, Renewal, Tokens};
use super::wall_clock;
use crate::pkce;
use crate::web;

const ISSUER: &str = "https://auth.openai.com";
const AUTHORIZE: &str = "https://auth.openai.com/api/accounts/authorize";
const TOKEN: &str = "https://auth.openai.com/api/accounts/oauth/token";
const REVOKE: &str = "https://auth.openai.com/api/accounts/oauth/revoke";
const KEYS: &str = "https://auth.openai.com/.well-known/jwks.json";
const RESOURCE: &str = "https://api.openai.com/v1";
pub(super) const UNREGISTERED_CLIENT: &str = "dynamic_agent_client";
const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
const SCOPES: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
const AGENT_NAME: &str = "PuriPuly Heart";
const LEEWAY: u64 = 120;
const ANSWERS_WITHIN: Duration = Duration::from_secs(20);
const USUAL_LIFE: f64 = 3_600.0;

const SIGN_IN_ENDED: [&str; 7] = [
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
    "invalid_client",
];
const OTHER_ERRORS: [&str; 6] = [
    "access_denied",
    "invalid_request",
    "invalid_scope",
    "unauthorized_client",
    "server_error",
    "temporarily_unavailable",
];

pub(super) struct Authorization {
    pub(super) state: String,
    pub(super) nonce: String,
    pub(super) verifier: String,
}

pub(super) struct Identity {
    pub(super) subject: String,
    pub(super) email: Option<String>,
}

pub(super) struct Issued {
    pub(super) tokens: Tokens,
    pub(super) id_token: Option<String>,
    pub(super) plan_usage: bool,
}

impl Authorization {
    pub(super) fn new() -> Self {
        Self {
            state: pkce::random::<32>(),
            nonce: pkce::random::<32>(),
            verifier: pkce::random::<64>(),
        }
    }

    pub(super) fn url(
        &self,
        redirect_uri: &str,
        host_id: &str,
        client_id: Option<&str>,
        login_hint: Option<&str>,
    ) -> String {
        let challenge = pkce::challenge(&self.verifier);
        let mut fields = vec![
            ("client_id", client_id.unwrap_or(UNREGISTERED_CLIENT)),
            ("ext_agent_host_id", host_id),
            ("response_type", "code"),
            ("redirect_uri", redirect_uri),
            ("scope", SCOPES),
            ("resource", RESOURCE),
            ("state", &self.state),
            ("nonce", &self.nonce),
            ("code_challenge_method", "S256"),
            ("code_challenge", &challenge),
        ];
        if client_id.is_none() {
            fields.push(("agent_name_hint", AGENT_NAME));
        }
        if let Some(hint) = login_hint {
            fields.push(("login_hint", hint));
        }
        format!("{AUTHORIZE}?{}", pkce::query(&fields))
    }
}

async fn ask(http: &HttpClients, url: &str, form: String) -> Result<Answer, TransportError> {
    let kind = "application/x-www-form-urlencoded";
    web::post(http, url, ANSWERS_WITHIN, kind, form).await
}

fn exchange_form(client_id: &str, code: &str, verifier: &str, redirect_uri: &str) -> String {
    pkce::query(&[
        ("grant_type", "authorization_code"),
        ("client_id", client_id),
        ("code", code),
        ("code_verifier", verifier),
        ("redirect_uri", redirect_uri),
        ("resource", RESOURCE),
    ])
}

fn renewal_form(account: &Account) -> String {
    pkce::query(&[
        ("grant_type", "refresh_token"),
        ("client_id", account.client_id.expose()),
        ("refresh_token", account.refresh.expose()),
        ("resource", RESOURCE),
    ])
}

fn revocation_form(account: &Account) -> String {
    pkce::query(&[
        ("token", account.refresh.expose()),
        ("token_type_hint", "refresh_token"),
        ("client_id", account.client_id.expose()),
    ])
}

pub(super) async fn exchange(
    http: &HttpClients,
    client_id: &str,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
) -> Result<Issued, Failure> {
    let form = exchange_form(client_id, code, verifier, redirect_uri);
    let answer = ask(http, TOKEN, form)
        .await
        .map_err(|error| offline(Phase::TokenExchange, error))?;
    exchanged(&answer, wall_clock())
}

fn exchanged(answer: &Answer, now: u64) -> Result<Issued, Failure> {
    let phase = Phase::TokenExchange;
    if answer.status != 200 {
        let code = error_code(answer).unwrap_or("token_exchange_failed");
        let refused = failure::account(phase, code, FailureCategory::Authentication);
        return Err(failure::answered(refused, answer.status));
    }
    issued(answer, None, phase, now)
}

pub(super) async fn renew(http: HttpClients, account: Account) -> Renewal {
    match ask(&http, TOKEN, renewal_form(&account)).await {
        Ok(answer) => renewal(&answer, &account.refresh, wall_clock()),
        Err(error) => {
            let failed = failure::session(Phase::RefreshRequest, "refresh_network_error");
            Renewal::Failed(failure::unreachable(failed, error))
        }
    }
}

fn renewal(answer: &Answer, refresh: &Secret, now: u64) -> Renewal {
    if answer.status != 200 {
        let code = error_code(answer).unwrap_or("refresh_failed");
        let failed = |phase| failure::answered(failure::session(phase, code), answer.status);
        return if SIGN_IN_ENDED.contains(&code) {
            Renewal::Ended(failed(Phase::RefreshRejected))
        } else {
            Renewal::Failed(failed(Phase::RefreshRequest))
        };
    }
    match issued(answer, Some(refresh), Phase::RefreshResponse, now) {
        Ok(issued) if issued.plan_usage => Renewal::Granted(issued.tokens),
        Ok(_) => Renewal::ScopeMissing(failure::session(
            Phase::RefreshResponse,
            "plan_scope_missing",
        )),
        Err(failure) => Renewal::Failed(failure),
    }
}

pub(super) async fn revoke(http: &HttpClients, account: &Account) -> Result<(), Failure> {
    let unconfirmed = || failure::session(Phase::RemoteRevoke, "remote_revocation_unconfirmed");
    match ask(http, REVOKE, revocation_form(account)).await {
        Ok(answer) if answer.status == 200 => Ok(()),
        Ok(answer) => Err(failure::answered(unconfirmed(), answer.status)),
        Err(error) => Err(failure::unreachable(unconfirmed(), error)),
    }
}

fn offline(phase: Phase, error: TransportError) -> Failure {
    let failed = failure::account(phase, "network_error", FailureCategory::Connectivity);
    failure::unreachable(failed, error)
}

fn error_code(answer: &Answer) -> Option<&'static str> {
    let answer = web::object(answer)?;
    let given = match &answer.get("error")? {
        Value::Object(error) => ["code", "type"]
            .into_iter()
            .filter_map(|name| error.get(name)?.as_str())
            .find(|code| !code.is_empty())?
            .to_owned(),
        error => error.as_str()?.to_owned(),
    };
    SIGN_IN_ENDED
        .into_iter()
        .chain(OTHER_ERRORS)
        .find(|known| **known == *given)
}

fn issued(
    answer: &Answer,
    before: Option<&Secret>,
    phase: Phase,
    now: u64,
) -> Result<Issued, Failure> {
    let text = |answer: &Map<String, Value>, name: &str| {
        answer
            .get(name)
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    };
    let read = |answer: Map<String, Value>| {
        let access = text(&answer, "access_token")?;
        let refresh = text(&answer, "refresh_token").map(Secret::from);
        let life = answer.get("expires_in").and_then(Value::as_f64);
        let life = life.filter(|life| *life > 0.0).unwrap_or(USUAL_LIFE);
        let scopes = text(&answer, "scope").unwrap_or_default();
        Some(Issued {
            tokens: Tokens {
                access: Secret::from(access),
                refresh: refresh.or_else(|| before.cloned())?,
                ends_at: now + (life * 1_000.0) as u64,
            },
            id_token: text(&answer, "id_token"),
            plan_usage: scopes.split_whitespace().any(|scope| scope == PLAN_SCOPE),
        })
    };
    web::object(answer).and_then(read).ok_or_else(|| {
        let invalid = failure::session(phase, "token_response_invalid");
        failure::answered(invalid, answer.status)
    })
}

#[derive(Deserialize)]
struct Claims {
    sub: String,
    nonce: String,
    #[serde(default)]
    email: Value,
}

pub(super) async fn identify(
    http: &HttpClients,
    token: &str,
    client_id: &str,
    nonce: &str,
) -> Result<Identity, Failure> {
    let phase = Phase::IdentityVerification;
    let keys = web::get(http, KEYS, ANSWERS_WITHIN)
        .await
        .map_err(|error| offline(phase, error))?;
    let known = web::object(&keys).filter(|_| keys.status == 200);
    let known = known.and_then(|mut answer| match answer.remove("keys") {
        Some(Value::Array(known)) => Some(known),
        _ => None,
    });
    let known = known.ok_or_else(|| {
        let failed = failure::account(phase, "jwks_unavailable", FailureCategory::Authentication);
        failure::answered(failed, keys.status)
    })?;
    verified(token, &known, client_id, nonce)
        .ok_or_else(|| failure::account(phase, "invalid_id_token", FailureCategory::Authentication))
}

fn verified(token: &str, keys: &[Value], client_id: &str, nonce: &str) -> Option<Identity> {
    let named = decode_header(token).ok()?.kid.unwrap_or_default();
    let key = keys.iter().rev().find(|key| key["kid"] == *named)?;
    let key = DecodingKey::from_rsa_components(key["n"].as_str()?, key["e"].as_str()?).ok()?;
    let mut rules = Validation::new(Algorithm::RS256);
    rules.leeway = LEEWAY;
    rules.set_audience(&[client_id]);
    rules.set_issuer(&[ISSUER]);
    rules.set_required_spec_claims(&["exp", "aud", "iss", "sub"]);
    let claims = decode::<Claims>(token, &key, &rules).ok()?.claims;
    if claims.nonce != nonce || claims.sub.is_empty() {
        return None;
    }
    Some(Identity {
        subject: claims.sub,
        email: claims.email.as_str().map(str::to_owned),
    })
}

#[cfg(test)]
mod tests;
