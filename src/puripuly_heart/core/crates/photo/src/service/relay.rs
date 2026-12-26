use std::time::{Duration, SystemTime, UNIX_EPOCH};

use puripuly_base::{Failure, FailureCategory};
use puripuly_network::first_party::{Answer, Evidence, media_type};
use puripuly_network::{HttpClients, TransportError};
use puripuly_relay::{Access, Token};
use reqwest::Response;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, RETRY_AFTER};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::UnboundedSender;
use tokio::time::timeout;
use url::Url;
use uuid::Uuid;

use super::responses::{bearer, finished, refuses};
use super::{News, Question, read, say};
use crate::picture::send_size;
use crate::problem::Problem;
use crate::wire::{Broken, Lines, Upload, Written};

const PROTOCOL: u32 = 2;
const PHOTO: &str = "photo_relay";
const ALLOWANCE: &str = "photo_relay_allowance";
const MOST_READ: usize = 64 * 1024;
const ALLOWANCE_WITHIN: Duration = Duration::from_secs(20);
const DAY: u64 = 86_400;
const LONGEST_WAIT: u64 = 7 * DAY;

#[derive(Clone)]
pub struct Line {
    pub access: Access,
    pub address: Url,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allowance {
    pub remaining: i64,
    pub daily: i64,
}

fn failed(operation: &str, code: &str, category: FailureCategory) -> Failure {
    Failure::new("provider.photo", operation, code, category)
}

impl Line {
    pub(super) async fn token(&self) -> Result<Token, Problem> {
        self.access.token().await.map_err(|failure| {
            use puripuly_relay::Problem as Refused;
            let code = match failure.problem {
                Refused::AuthenticationFailed => "photo_authentication_failed",
                Refused::AuthenticationUnavailable => "photo_provider_unavailable",
                Refused::RateLimited => "photo_quota_exhausted",
                Refused::EdgeChallenge | Refused::UnexpectedHtml | Refused::InvalidResponse => {
                    "photo_stream_invalid"
                }
                Refused::UnexpectedStatus => "photo_request_rejected",
                _ => "photo_transport_failed",
            };
            if failure.evidence.is_some() {
                let failure = failure.describe("provider.photo", "photo_broker_token", code);
                log::warn!("[Photo] {failure}");
            }
            Problem::last(code)
        })
    }

    pub(super) async fn ask(
        &self,
        http: &HttpClients,
        token: Token,
        question: &Question,
        told: &UnboundedSender<News>,
    ) -> Result<(), Problem> {
        let line = http
            .first_party(&self.address)
            .map_err(|error| lost(PHOTO, error))?;
        let asking = line
            .client
            .post(self.address.clone())
            .header(AUTHORIZATION, bearer(token.expose())?)
            .header(CONTENT_TYPE, "application/json")
            .header("x-puripuly-photo-layout", "1")
            .header("x-puripuly-photo-font", "1")
            .body(Upload::body(
                body(question, &Uuid::new_v4().simple().to_string()),
                told.clone(),
            ));
        let broken = |error: reqwest::Error| lost(PHOTO, line.error(&error));
        let answering = async {
            let response = asking.send().await.map_err(broken)?;
            answered(response, broken, told).await
        };
        super::within(answering).await.inspect_err(|problem| {
            if *problem == Problem::REFUSED_KEY {
                self.access.refused(&token);
            }
        })
    }

    pub(crate) async fn allowance(&self, http: &HttpClients) -> Option<Allowance> {
        let asking = async {
            let token = self.token().await.ok()?;
            let mut address = self.address.clone();
            address.path_segments_mut().ok()?.push("allowance");
            let line = http
                .first_party(&address)
                .map_err(|error| lost(ALLOWANCE, error))
                .ok()?;
            let asking = line
                .client
                .post(address)
                .header(AUTHORIZATION, bearer(token.expose()).ok()?)
                .header(CONTENT_TYPE, "application/json")
                .body("{}");
            let broken = |error: reqwest::Error| lost(ALLOWANCE, line.error(&error));
            let response = asking.send().await.map_err(broken).ok()?;
            let answer = Answer::read(response, MOST_READ)
                .await
                .map_err(broken)
                .ok()?;
            if answer.status != 200 || answer.evidence.shape.is_some() {
                if refusal(ALLOWANCE, &answer) == Problem::REFUSED_KEY {
                    self.access.refused(&token);
                }
                return None;
            }
            allowance(answer.json.as_ref()?)
        };
        timeout(ALLOWANCE_WITHIN, asking).await.ok().flatten()
    }
}

pub(crate) async fn answered(
    response: Response,
    broken: impl Fn(reqwest::Error) -> Problem,
    told: &UnboundedSender<News>,
) -> Result<(), Problem> {
    let page = Evidence::of(response.headers(), &[]).shape.is_some();
    let events = media_type(response.headers()) == "text/event-stream";
    if response.status() != 200 || !events || page {
        let answer = Answer::read(response, MOST_READ).await.map_err(broken)?;
        return Err(refusal(PHOTO, &answer));
    }
    let mut lines = Lines::of(response);
    loop {
        let data = lines.data().await.map_err(|cut| match cut {
            Broken::Off(error) => broken(error),
            Broken::Cut => Problem::INCOMPLETE,
        })?;
        match hear(&read(&data.ok_or(Problem::INCOMPLETE)?)?)? {
            Some(News::Text(text)) => say(told, text),
            Some(news) => {
                let _ = told.send(news);
                return Ok(());
            }
            None => {}
        }
    }
}

pub(crate) fn body(question: &Question, id: &str) -> Vec<u8> {
    Written::Ascii.write(&json!({
        "photo_protocol": PROTOCOL,
        "request_id": id,
        "image_base64": question.picture.jpeg_base64,
        "image_size": send_size(question.picture.size),
        "target_language": question.language,
    }))
}

pub(crate) fn allowance(told: &Map<String, Value>) -> Option<Allowance> {
    let number = |name: &str| told.get(name).and_then(Value::as_i64);
    let (remaining, daily) = (number("remaining")?, number("allowance")?);
    (daily >= 1 && (0..=daily).contains(&remaining)).then_some(Allowance { remaining, daily })
}

fn hear(event: &Map<String, Value>) -> Result<Option<News>, Problem> {
    match event
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
    {
        "text_delta" => match event.get("text") {
            Some(Value::String(text)) => Ok(Some(News::Text(text.clone()))),
            _ => Err(Problem::INVALID),
        },
        "completed" => {
            let response = event.get("response").and_then(Value::as_object);
            let response = response.filter(|response| {
                response
                    .get("status")
                    .is_some_and(|status| status == "completed")
            });
            let response = response.ok_or(Problem::INCOMPLETE)?;
            if refuses(response) {
                return Err(Problem::UNSAFE);
            }
            Ok(Some(finished(response)))
        }
        kind @ ("response.failed" | "response.incomplete" | "error") => {
            let own = event.get("error").filter(|error| super::told(Some(error)));
            let nested = event
                .get("response")
                .and_then(|response| response.get("error"));
            Err(Problem::of_event(
                own.or(nested),
                kind == "response.incomplete",
            ))
        }
        "response.refusal.delta" | "response.refusal.done" => Err(Problem::UNSAFE),
        "response.output_text.delta" | "response.completed" => Err(Problem::INVALID),
        _ => Ok(None),
    }
}

fn lost(operation: &str, error: TransportError) -> Problem {
    let problem = Problem::from(error);
    let category = match error {
        TransportError::Timeout => FailureCategory::Timeout,
        _ => FailureCategory::Connectivity,
    };
    let failure = failed(operation, problem.code, category).with("reason", error.reason());
    log::warn!("[Photo] {failure} reason={}", error.reason());
    problem
}

fn refusal(operation: &str, answer: &Answer) -> Problem {
    let code = answer.error().and_then(|error| error["code"].as_str());
    let shape = answer.evidence.shape;
    let problem = match (answer.status, code) {
        (401, Some("service_authentication_failed")) => Problem::REFUSED_KEY,
        (429, Some("service_allowance_exhausted")) => Problem {
            wait: Some(Duration::from_secs(until_more(&answer.headers))),
            ..Problem::last("photo_allowance_exhausted")
        },
        (200, _) => Problem::INVALID,
        (status, _) if shape.is_some() && status != 429 => Problem::INVALID,
        (401 | 403, _) => Problem::REJECTED,
        (status, _) => Problem::of_status(status),
    };
    let category = match problem.code {
        "photo_authentication_failed" => FailureCategory::Authentication,
        _ if answer.status == 429 => FailureCategory::RateLimit,
        "photo_provider_unavailable" => FailureCategory::Unavailable,
        _ => FailureCategory::Provider,
    };
    let mut failure = failed(operation, problem.code, category);
    failure.status = Some(answer.status);
    let shape = shape.map_or("none", puripuly_network::first_party::Shape::as_str);
    log::warn!(
        "[Photo] {failure} status={} response_shape={shape} ray={}",
        answer.status,
        answer.evidence.ray.as_deref().unwrap_or("none"),
    );
    problem
}

fn until_more(headers: &HeaderMap) -> u64 {
    let stated = headers
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok());
    let stated = stated.filter(|text| {
        text.len() <= 12 && !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
    });
    match stated.and_then(|text| text.parse::<u64>().ok()) {
        Some(seconds) => seconds.min(LONGEST_WAIT),
        None => {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            DAY - now.as_secs() % DAY
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{Allowance, allowance};

    #[test]
    fn only_a_possible_allowance_is_believed() {
        let told = |told: serde_json::Value| allowance(told.as_object().unwrap());
        let known = |remaining, daily| Some(Allowance { remaining, daily });
        assert_eq!(told(json!({ "remaining": 0, "allowance": 5 })), known(0, 5));
        assert_eq!(told(json!({ "remaining": 5, "allowance": 5 })), known(5, 5));
        for wrong in [
            json!({ "remaining": 6, "allowance": 5 }),
            json!({ "remaining": -1, "allowance": 5 }),
            json!({ "remaining": 0, "allowance": 0 }),
            json!({ "remaining": 1.5, "allowance": 5 }),
            json!({ "remaining": true, "allowance": 5 }),
            json!({ "allowance": 5 }),
        ] {
            assert_eq!(told(wrong.clone()), None, "{wrong}");
        }
    }
}
