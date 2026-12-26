use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use bytes::Bytes;
use puripuly_base::FailureCategory;
use puripuly_network::HttpClients;
use puripuly_network::first_party::{
    Answer, Evidence as Seen, FirstParty, first_party_origin, media_type,
};
use reqwest::Response;
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Serialize;
use serde_json::{Map, Value};
use url::Url;

use crate::access::{Access, MOST_READ, at, connect_ahead};
use crate::failure::{Endpoint, Evidence, Problem, RelayFailure};

pub const PROTOCOL: u32 = 11;
const MAX_REQUESTS: u32 = 15;
const MOST_CLASSIFIED: usize = 64 * 1024;
const MOST_ASKED: usize = 1024 * 1024;
const MOST_REPORTED: usize = 25_000_000;
const MOST_STREAMED: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    Work,
    Social,
    OutOfScope,
    Unclear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Effort {
    Low,
    Medium,
    High,
}

#[derive(Debug)]
pub struct Prompt {
    id: String,
    requests: AtomicU32,
}

#[derive(Clone, Debug)]
pub struct Reply<'a> {
    pub input: &'a [Value],
    pub effort: Effort,
    pub route: Route,
    pub allow_tools: bool,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub ticket: String,
    pub codes: Vec<String>,
    pub bundle: Bytes,
}

#[derive(Clone)]
pub struct Relay {
    access: Access,
    origin: Arc<Url>,
}

#[derive(Serialize)]
struct Classified<'a> {
    agent_protocol: u32,
    input: &'a [Value],
    turn_id: &'a str,
}

#[derive(Serialize)]
struct Asked<'a> {
    agent_protocol: u32,
    input: &'a [Value],
    turn_id: &'a str,
    effort: Effort,
    route: Route,
    allow_tools: bool,
}

struct Sent<'a> {
    endpoint: Endpoint,
    line: FirstParty<'a>,
    response: Response,
}

impl Prompt {
    pub fn new(id: String) -> Self {
        Self {
            id,
            requests: AtomicU32::new(0),
        }
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn left(&self) -> u32 {
        MAX_REQUESTS - self.requests.load(Ordering::Relaxed)
    }

    pub fn count(&self) -> bool {
        let more = |sent| (sent < MAX_REQUESTS).then_some(sent + 1);
        let counted = self
            .requests
            .try_update(Ordering::Relaxed, Ordering::Relaxed, more);
        counted.is_ok()
    }

    pub fn exhaust(&self) {
        self.requests.store(MAX_REQUESTS, Ordering::Relaxed);
    }
}

impl Relay {
    pub fn new(access: Access, address: &str, loopback: bool) -> Option<Self> {
        let origin = address.trim().strip_suffix("/v1/respond")?;
        Some(Self {
            access,
            origin: Arc::new(first_party_origin(origin, loopback)?),
        })
    }

    pub fn access(&self) -> &Access {
        &self.access
    }

    pub async fn connect_ahead(&self) {
        self.access.connect_ahead().await;
        connect_ahead(self.http(), Url::clone(&self.origin), Endpoint::Respond).await;
    }

    pub async fn classify(
        &self,
        prompt: &Prompt,
        input: &[Value],
    ) -> Result<Map<String, Value>, RelayFailure> {
        let asked = Classified {
            agent_protocol: PROTOCOL,
            input,
            turn_id: &prompt.id,
        };
        let body = written(&asked, MOST_CLASSIFIED)?;
        let headers = kind("application/json");
        let sent = self
            .send(Endpoint::Classify, Some(prompt), headers, body)
            .await?;
        let answer = sent.read().await?;
        let unusable =
            || RelayFailure::unusable(Problem::InvalidResponse, Endpoint::Classify, &answer);
        answer.json.clone().ok_or_else(unusable)
    }

    pub async fn respond(
        &self,
        prompt: &Prompt,
        reply: &Reply<'_>,
        mut told: impl FnMut(String) + Send,
    ) -> Result<Map<String, Value>, RelayFailure> {
        let asked = Asked {
            agent_protocol: PROTOCOL,
            input: reply.input,
            turn_id: &prompt.id,
            effort: reply.effort,
            route: reply.route,
            allow_tools: reply.allow_tools,
        };
        let body = written(&asked, MOST_ASKED)?;
        let mut headers = kind("application/json");
        headers.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));
        let mut sent = self
            .send(Endpoint::Respond, Some(prompt), headers, body)
            .await?;
        if media_type(sent.response.headers()) != "text/event-stream" {
            let answer = sent.read().await?;
            return Err(RelayFailure::unusable(
                Problem::StreamInvalid,
                Endpoint::Respond,
                &answer,
            ));
        }
        let answer = seen(&sent.response);
        let mut events = Events::default();
        let mut whole = None;
        while let Some(chunk) = sent.next(&answer).await? {
            for event in events.take(&chunk) {
                let event = match event {
                    Line::Data(data) if whole.is_none() => read_event(&data, &answer)?,
                    Line::Page(start) => {
                        let mut page = seen(&sent.response);
                        page.evidence = Seen::of(&page.headers, &start);
                        match RelayFailure::page(Endpoint::Respond, &page) {
                            Some(failure) => return Err(failure),
                            None => continue,
                        }
                    }
                    _ => {
                        return Err(RelayFailure::unusable(
                            Problem::StreamInvalid,
                            Endpoint::Respond,
                            &answer,
                        ));
                    }
                };
                match event {
                    Event::Text(text) => told(text),
                    Event::Completed(response) => whole = Some(response),
                }
            }
        }
        let cut = || RelayFailure::unusable(Problem::StreamInterrupted, Endpoint::Respond, &answer);
        whole.filter(|_| events.data.is_none()).ok_or_else(cut)
    }

    pub async fn send_report(&self, report: Report) -> Result<(), RelayFailure> {
        let codes = report.codes.iter().all(|code| is_word(code, 96, "_.:-"));
        let whole = !report.bundle.is_empty()
            && report.bundle.len() <= MOST_REPORTED
            && is_ticket(&report.ticket)
            && report.codes.len() <= 10
            && codes;
        if !whole {
            return Err(Problem::InvalidReport.into());
        }
        let invalid = |_| RelayFailure::from(Problem::InvalidReport);
        let codes = Value::from(report.codes).to_string();
        let mut headers = kind("application/gzip");
        for (name, value) in [
            ("x-agent-protocol", "3"),
            ("x-support-ticket", &report.ticket),
            ("x-app-version", env!("CARGO_PKG_VERSION")),
            ("x-diagnostic-codes", &codes),
        ] {
            headers.insert(name, value.parse().map_err(invalid)?);
        }
        let sent = self
            .send(Endpoint::Support, None, headers, report.bundle)
            .await?;
        let answer = sent.read().await?;
        let ticket = answer.json.as_ref().and_then(|json| json.get("ticket"));
        if ticket.is_none_or(|ticket| *ticket != report.ticket) {
            return Err(RelayFailure::unusable(
                Problem::InvalidReceipt,
                Endpoint::Support,
                &answer,
            ));
        }
        Ok(())
    }

    fn http(&self) -> &HttpClients {
        self.access.http()
    }

    async fn send(
        &self,
        endpoint: Endpoint,
        prompt: Option<&Prompt>,
        headers: HeaderMap,
        body: Bytes,
    ) -> Result<Sent<'_>, RelayFailure> {
        let lost = |error| RelayFailure::unreachable(endpoint, error);
        let url = at(&self.origin, path(endpoint));
        let mut renewed = false;
        loop {
            let token = self.access.token().await?;
            if prompt.is_some_and(|prompt| !prompt.count()) {
                return Err(Problem::TurnExhausted.into());
            }
            let line = self.http().first_party(&url).map_err(lost)?;
            let asking = line.client.post(url.clone()).headers(headers.clone());
            let asking = asking.header(AUTHORIZATION, bearer(token.expose())?);
            let response = asking
                .body(body.clone())
                .send()
                .await
                .map_err(|error| lost(line.error(&error)))?;
            let sent = Sent {
                endpoint,
                line,
                response,
            };
            if sent.response.status() == 200 {
                return Ok(sent);
            }
            let answer = sent.read().await?;
            let code = answer.error().and_then(|error| error["code"].as_str());
            if renewed || answer.status != 401 || code != Some("service_authentication_failed") {
                return Err(refusal(endpoint, &answer));
            }
            self.access.refused(&token);
            renewed = true;
        }
    }
}

impl Sent<'_> {
    async fn read(self) -> Result<Answer, RelayFailure> {
        let started = seen(&self.response);
        if let Some(failure) = RelayFailure::page(self.endpoint, &started) {
            return Err(failure);
        }
        let answer = Answer::read(self.response, MOST_READ)
            .await
            .map_err(|error| {
                RelayFailure::cut_short(self.endpoint, &started, self.line.error(&error))
            })?;
        match RelayFailure::page(self.endpoint, &answer) {
            Some(failure) => Err(failure),
            None => Ok(answer),
        }
    }

    async fn next(&mut self, answer: &Answer) -> Result<Option<Vec<u8>>, RelayFailure> {
        let chunk = self.response.chunk().await;
        chunk.map(|chunk| chunk.map(Vec::from)).map_err(|error| {
            RelayFailure::cut_short(self.endpoint, answer, self.line.error(&error))
        })
    }
}

enum Event {
    Text(String),
    Completed(Map<String, Value>),
}

#[derive(Debug, PartialEq)]
enum Line {
    Data(Vec<u8>),
    Page(Vec<u8>),
    TooLong,
}

#[derive(Default)]
struct Events {
    line: Vec<u8>,
    data: Option<Vec<u8>>,
}

impl Events {
    fn take(&mut self, chunk: &[u8]) -> Vec<Line> {
        let mut found = Vec::new();
        let mut rest = chunk;
        while let Some(end) = rest.iter().position(|byte| *byte == b'\n') {
            self.line.extend_from_slice(&rest[..end]);
            rest = &rest[end + 1..];
            let line = self.line.strip_suffix(b"\r").unwrap_or(&self.line);
            if let Some(part) = line.strip_prefix(b"data:") {
                let part = part.strip_prefix(b" ").unwrap_or(part);
                match &mut self.data {
                    Some(data) => {
                        data.push(b'\n');
                        data.extend_from_slice(part);
                    }
                    None => self.data = Some(part.to_vec()),
                }
            } else if line.is_empty() {
                found.extend(self.data.take().map(Line::Data));
            } else if line.trim_ascii_start().starts_with(b"<") {
                found.push(Line::Page(line[..line.len().min(512)].to_vec()));
            }
            self.line.clear();
        }
        self.line.extend_from_slice(rest);
        if self.line.len() + self.data.as_ref().map_or(0, Vec::len) > MOST_STREAMED {
            found.push(Line::TooLong);
        }
        found
    }
}

fn read_event(data: &[u8], answer: &Answer) -> Result<Event, RelayFailure> {
    let unusable = |problem| RelayFailure::unusable(problem, Endpoint::Respond, answer);
    let Ok(Value::Object(mut event)) = serde_json::from_slice(data) else {
        return Err(unusable(Problem::StreamInvalid));
    };
    match (event.get("type").and_then(Value::as_str), event.len()) {
        (Some("text_delta"), 2) => {
            if let Some(Value::String(text)) = event.remove("text") {
                return Ok(Event::Text(text));
            }
        }
        (Some("completed"), 2) => {
            if let Some(Value::Object(response)) = event.remove("response")
                && response.get("output").is_some_and(Value::is_array)
            {
                return Ok(Event::Completed(response));
            }
        }
        (Some("error"), _) => {
            let error = event.get("error").and_then(Value::as_object);
            let code = error
                .and_then(|error| error.get("code"))
                .and_then(Value::as_str);
            let unavailable = FailureCategory::Unavailable;
            match code {
                Some("service_shutdown") => {
                    let evidence = Evidence::answered(Endpoint::Respond, answer, unavailable);
                    return Err(RelayFailure::because(Problem::Shutdown, evidence));
                }
                Some("upstream_unavailable") => {
                    let mut failure = unusable(Problem::StreamInterrupted);
                    if let Some(evidence) = &mut failure.evidence {
                        evidence.category = unavailable;
                    }
                    return Err(failure);
                }
                _ => {}
            }
        }
        _ => {}
    }
    Err(unusable(Problem::StreamInvalid))
}

fn refusal(endpoint: Endpoint, answer: &Answer) -> RelayFailure {
    use FailureCategory as Category;
    let code = answer.error().and_then(|error| error["code"].as_str());
    let (problem, category) = match (answer.status, code.unwrap_or_default()) {
        (401 | 503, "service_authentication_failed") => {
            (Problem::AuthenticationFailed, Category::Authentication)
        }
        (400, "unsupported_agent_protocol") => (Problem::UnsupportedProtocol, Category::Provider),
        (400, "invalid_request") => (Problem::Rejected, Category::Provider),
        (413, "request_too_large") => (Problem::TooLarge, Category::Provider),
        (429, "service_busy") => (Problem::Busy, Category::RateLimit),
        (429, "service_turn_exhausted") => (Problem::TurnExhausted, Category::RateLimit),
        (503, "service_shutdown") => (Problem::Shutdown, Category::Unavailable),
        (503 | 429, "service_allowance_exhausted") => {
            (Problem::AllowanceExhausted, Category::Quota)
        }
        (429, _) => (Problem::RateLimited, Category::RateLimit),
        _ => return RelayFailure::unusable(Problem::UnexpectedStatus, endpoint, answer),
    };
    RelayFailure::because(problem, Evidence::answered(endpoint, answer, category))
}

fn seen(response: &Response) -> Answer {
    Answer {
        status: response.status().as_u16(),
        headers: response.headers().clone(),
        evidence: Seen::of(response.headers(), &[]),
        json: None,
    }
}

fn path(endpoint: Endpoint) -> &'static str {
    match endpoint {
        Endpoint::Token => "/v1/puri/token",
        Endpoint::Classify => "/v1/classify",
        Endpoint::Respond => "/v1/respond",
        Endpoint::Support => "/v1/support",
    }
}

fn kind(media: &'static str) -> HeaderMap {
    HeaderMap::from_iter([(CONTENT_TYPE, HeaderValue::from_static(media))])
}

fn bearer(token: &str) -> Result<HeaderValue, RelayFailure> {
    let mut value = HeaderValue::from_str(&format!("Bearer {token}"))
        .map_err(|_| Problem::AuthenticationFailed)?;
    value.set_sensitive(true);
    Ok(value)
}

fn written(body: &impl Serialize, limit: usize) -> Result<Bytes, RelayFailure> {
    let body = serde_json::to_vec(body).map_err(|_| Problem::Rejected)?;
    if body.len() > limit {
        return Err(Problem::TooLarge.into());
    }
    Ok(body.into())
}

fn is_ticket(text: &str) -> bool {
    text.strip_prefix("PP-").is_some_and(|id| {
        id.len() == 16
            && id
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'A'..=b'F'))
    })
}

fn is_word(text: &str, limit: usize, marks: &str) -> bool {
    text.len() <= limit
        && text.starts_with(|first: char| first.is_ascii_alphanumeric())
        && text
            .chars()
            .all(|next| next.is_ascii_alphanumeric() || marks.contains(next))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_joined_across_reads() {
        let mut events = Events::default();
        let mut found = Vec::new();
        for part in ["da", "ta: a\r\ndata:b\n", "\r", "\n: note\n\n<html>\nda"] {
            found.extend(events.take(part.as_bytes()));
        }
        let page = Line::Page(b"<html>".to_vec());
        assert_eq!(found, [Line::Data(b"a\nb".to_vec()), page]);
        assert_eq!(events.data, None);
        events.take(b"ta: cut\n");
        assert_eq!(events.data.as_deref(), Some(&b"cut"[..]));
    }
}
