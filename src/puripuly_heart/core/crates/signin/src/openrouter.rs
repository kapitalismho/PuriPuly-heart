use std::time::Duration;

use puripuly_base::Failure;
use puripuly_network::{Answer, HttpClients};
use puripuly_secrets::Secret;
use puripuly_translation::{KeyCheck, openrouter_auth};
use serde_json::{Value, json};

use crate::loopback::{Loopback, Service};
use crate::pkce;
use crate::web;

const AUTHORIZE: &str = "https://openrouter.ai/auth";
const KEYS: &str = "https://openrouter.ai/api/v1/auth/keys";
const HOMEPAGE: &str = "https://puripulyheart.salee.sarl";
const RETURNS_WITHIN: Duration = Duration::from_secs(180);
const ANSWERS_WITHIN: Duration = Duration::from_secs(15);

struct Authorization {
    url: String,
    state: String,
    verifier: String,
}

pub async fn sign_in(
    http: &HttpClients,
    locale: &str,
    show: impl FnOnce(&str) -> bool + Send,
) -> Result<Secret, Failure> {
    let loopback = Loopback::bind(Service::OpenRouter, locale).map_err(|error| {
        openrouter_auth::failed("listener_start", "setup")
            .with("error", format!("{:?}", error.kind()))
    })?;
    let authorization = Authorization::new();
    if !show(&authorization.url) {
        return Err(openrouter_auth::failed("browser_launch", "setup"));
    }
    let returned = tokio::time::timeout(RETURNS_WITHIN, loopback.wait(&authorization.state))
        .await
        .map_err(|_| openrouter_auth::failed("callback_wait", "callback_timeout"))?;
    let code = returned
        .answer
        .map_err(|_| openrouter_auth::failed("callback_wait", "access_denied"))?;
    let stage = "code_exchange";
    let body = question(&code, &authorization.verifier);
    let answer = web::post(http, KEYS, ANSWERS_WITHIN, "application/json", body)
        .await
        .map_err(|error| openrouter_auth::unreachable(stage, &error))?;
    let key = key(&answer)?;
    KeyCheck::OpenRouter
        .run(&puripuly_network::Secret::new(key.expose()), http)
        .await?;
    Ok(key)
}

impl Authorization {
    fn new() -> Self {
        Self::of(pkce::random::<64>(), pkce::random::<24>())
    }

    fn of(verifier: String, state: String) -> Self {
        let query = pkce::query(&[
            ("callback_url", HOMEPAGE),
            ("code_challenge", &pkce::challenge(&verifier)),
            ("code_challenge_method", "S256"),
            ("state", &state),
        ]);
        Self {
            url: format!("{AUTHORIZE}?{query}"),
            state,
            verifier,
        }
    }
}

fn question(code: &str, verifier: &str) -> String {
    json!({"code": code, "code_verifier": verifier, "code_challenge_method": "S256"}).to_string()
}

fn key(answer: &Answer) -> Result<Secret, Failure> {
    let stage = "code_exchange";
    if !(200..300).contains(&answer.status) {
        return Err(openrouter_auth::refused(stage, answer.status));
    }
    web::object(answer)
        .and_then(|mut answer| match answer.remove("key") {
            Some(Value::String(key)) => Some(Secret::from(key)),
            _ => None,
        })
        .filter(|key| !key.is_blank())
        .ok_or_else(|| openrouter_auth::failed(stage, "invalid_response"))
}

#[cfg(test)]
mod tests;
