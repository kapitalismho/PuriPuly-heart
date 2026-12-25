use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use puripuly_network::{
    Frame, HttpClients, Secret, Socket, SocketError, TransportError, proxy_for,
};
use reqwest::header::HeaderValue;
use tokio::time::timeout;
use url::Url;

use crate::gemini::refusal_category;
use crate::scribe;
use crate::{deepgram, failure, soniox};

const GEMINI_MODELS: &str = "https://generativelanguage.googleapis.com/v1beta/models";
const GEMINI_ANSWERS: Duration = Duration::from_secs(5);
const SCRIBE_STARTS: Duration = Duration::from_secs(10);
const FAREWELL: Duration = Duration::from_secs(5);
const NORMAL: u16 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyCheck {
    Deepgram,
    Gemini,
    Scribe,
    Soniox,
}

impl KeyCheck {
    pub async fn run(self, key: &Secret, http: &HttpClients) -> Result<(), Failure> {
        match self {
            Self::Deepgram => deepgram::verify(http, key).await,
            Self::Gemini => ask_gemini(http, key, GEMINI_MODELS).await,
            Self::Scribe => scribe(http, key, scribe::ENDPOINT).await,
            Self::Soniox => soniox::verify(http, key).await,
        }
    }
}

async fn ask_gemini(http: &HttpClients, key: &Secret, address: &str) -> Result<(), Failure> {
    let unreachable = |error: TransportError| {
        let category = match error {
            TransportError::Timeout => FailureCategory::Timeout,
            TransportError::Misconfigured(_) => FailureCategory::Unknown,
            _ => FailureCategory::Connectivity,
        };
        of_gemini(category).with("transport_error", error.reason())
    };
    let mut credential = HeaderValue::from_str(key.expose())
        .map_err(|_| of_gemini(FailureCategory::Unknown).with("reason", "invalid_credential"))?;
    credential.set_sensitive(true);
    let client = http.outside().map_err(unreachable)?;
    let asking = client
        .get(address)
        .header("x-goog-api-key", credential)
        .timeout(GEMINI_ANSWERS)
        .send();
    let answer = asking.await.map_err(|error| {
        let proxied =
            Url::parse(address).is_ok_and(|url| proxy_for(&url).is_ok_and(|proxy| proxy.is_some()));
        unreachable(TransportError::of(&error, proxied))
    })?;
    let status = answer.status().as_u16();
    if status == 200 {
        return Ok(());
    }
    let body = answer.text().await.unwrap_or_default();
    let mut refused = of_gemini(refusal_category(status, &body));
    refused.status = Some(status);
    Err(refused)
}

fn of_gemini(category: FailureCategory) -> Failure {
    let name = failure::category_text(category);
    Failure::new(
        "provider.llm",
        "key_verification",
        &format!("provider.{name}"),
        category,
    )
    .with("provider", "gemini")
}

async fn scribe(http: &HttpClients, key: &Secret, endpoint: &str) -> Result<(), Failure> {
    let broken = |error: &SocketError| {
        failure::socket(scribe::PROVIDER, "probe", "provider_not_ready", error)
    };
    let line = scribe::line(http, key)?;
    let url = scribe::address(endpoint, None, &[], false)?;
    let mut socket = Socket::connect(&line.client, &url, line.headers, line.within)
        .await
        .map_err(|error| broken(&error))?;
    let started = timeout(SCRIBE_STARTS, socket.listener.next())
        .await
        .unwrap_or(Err(SocketError::Transport(TransportError::Timeout)));
    let _ = timeout(FAREWELL, socket.sender.close(NORMAL)).await;
    let message = match started.map_err(|error| broken(&error))? {
        Frame::Text(text) => serde_json::from_str(&text),
        Frame::Binary(bytes) => serde_json::from_slice(&bytes),
    };
    scribe::read_start(&message.unwrap_or_default())
        .map(|_| ())
        .map_err(|failure| *failure)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::stand_in::StandIn;

    fn told(checked: Result<(), Failure>) -> Option<(String, Option<u16>)> {
        checked.err().map(|failure| (failure.code, failure.status))
    }

    #[tokio::test]
    async fn gemini_is_asked_for_its_models() {
        let wrong_key = json!({"error": {
            "code": 400,
            "message": "API key not valid. Please pass a valid API key.",
            "status": "INVALID_ARGUMENT",
        }});
        let other = json!({"error": {
            "code": 400,
            "message": "Page size is too large.",
            "status": "INVALID_ARGUMENT",
        }});
        for (reply, body, expected) in [
            ("200 OK", json!({}), None),
            ("400 Bad Request", wrong_key, Some(("provider.auth", 400))),
            (
                "400 Bad Request",
                other,
                Some(("provider.invalid_response", 400)),
            ),
            ("401 Unauthorized", json!({}), Some(("provider.auth", 401))),
            (
                "402 Payment Required",
                json!({}),
                Some(("provider.unknown", 402)),
            ),
            (
                "429 Too Many Requests",
                json!({}),
                Some(("provider.rate_limit", 429)),
            ),
            (
                "503 Service Unavailable",
                json!({}),
                Some(("provider.service_unavailable", 503)),
            ),
        ] {
            let server = StandIn::new().await;
            let address = format!("http://127.0.0.1:{}/v1beta/models", server.port);
            let (http, key) = (HttpClients::new(), Secret::new("key"));
            let body = body.to_string();
            let (checked, asked) = tokio::join!(
                ask_gemini(&http, &key, &address),
                server.reply(reply, &body)
            );
            assert!(asked.starts_with("GET /v1beta/models HTTP/1.1"), "{asked}");
            assert!(asked.contains("x-goog-api-key: key"), "{asked}");
            let expected = expected.map(|(code, status)| (code.to_owned(), Some(status)));
            assert_eq!(told(checked), expected);
        }
    }

    #[tokio::test]
    async fn scribe_accepts_a_key_by_starting_a_session() {
        let started = json!({"message_type": "session_started", "session_id": "one"});
        let refused = json!({"message_type": "auth_error", "error": "private"});
        let mute = json!({"message_type": "session_started"});
        for (answer, expected) in [
            (started, None),
            (refused, Some("stt.scribe_auth_error")),
            (mute, Some("stt.scribe_session_started_missing_id")),
        ] {
            let server = StandIn::new().await;
            let address = format!("ws://127.0.0.1:{}/realtime", server.port);
            let (http, key) = (HttpClients::new(), Secret::new("key"));
            let answering = async {
                let mut caller = server.answer().await;
                assert_eq!(caller.asked.headers()["xi-api-key"], "key");
                caller.tell(answer).await;
                caller.is_left().await;
            };
            let (checked, ()) = tokio::join!(scribe(&http, &key, &address), answering);
            let expected = expected.map(|code| (code.to_owned(), None));
            assert_eq!(told(checked), expected);
        }
        let server = StandIn::new().await;
        let address = format!("ws://127.0.0.1:{}/realtime", server.port);
        let (http, key) = (HttpClients::new(), Secret::new("key"));
        let answering = server.reply("401 Unauthorized", "{}");
        let (checked, _) = tokio::join!(scribe(&http, &key, &address), answering);
        let failure = checked.unwrap_err();
        assert_eq!(failure.category, FailureCategory::Authentication);
        assert_eq!(failure.status, Some(401));
    }
}
