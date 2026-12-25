use reqwest::header::{CONTENT_TYPE, HeaderMap, RETRY_AFTER};
use reqwest::{Client, Response};
use serde_json::{Map, Value};
use url::{Host, Url};

use crate::{HttpClients, TransportError, proxy_for};

const LOOKED_AT: usize = 512;
const DAY_MS: f64 = 86_400_000.0;
const USUAL_WAIT_MS: u64 = 30_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    EdgeChallenge,
    Html,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Evidence {
    pub ray: Option<String>,
    pub shape: Option<Shape>,
}

#[derive(Debug)]
pub struct Answer {
    pub status: u16,
    pub headers: HeaderMap,
    pub evidence: Evidence,
    pub json: Option<Map<String, Value>>,
}

pub struct FirstParty<'a> {
    pub client: &'a Client,
    proxied: bool,
}

impl Shape {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EdgeChallenge => "edge_challenge",
            Self::Html => "html",
        }
    }
}

impl Evidence {
    pub fn of(headers: &HeaderMap, body: &[u8]) -> Self {
        let text = |name: &str| headers.get(name).and_then(|value| value.to_str().ok());
        let challenged = text("cf-mitigated")
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("challenge"));
        let html = matches!(
            media_type(headers).as_str(),
            "text/html" | "application/xhtml+xml"
        );
        Self {
            ray: text("cf-ray").filter(|ray| is_ray(ray)).map(str::to_owned),
            shape: match () {
                () if challenged => Some(Shape::EdgeChallenge),
                () if html || starts_html(body) => Some(Shape::Html),
                () => None,
            },
        }
    }
}

impl Answer {
    pub async fn read(mut response: Response, limit: usize) -> Result<Self, reqwest::Error> {
        let mut answer = Self {
            status: response.status().as_u16(),
            evidence: Evidence::of(response.headers(), &[]),
            headers: response.headers().clone(),
            json: None,
        };
        if answer.evidence.shape.is_some() {
            return Ok(answer);
        }
        let json = media_type(&answer.headers) == "application/json";
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            let looked = body.len();
            body.extend_from_slice(&chunk[..chunk.len().min(limit.max(LOOKED_AT) + 1 - looked)]);
            if looked < LOOKED_AT {
                let start = &body[..body.len().min(LOOKED_AT)];
                answer.evidence = Evidence::of(&answer.headers, start);
            }
            let enough = if json { limit } else { LOOKED_AT };
            if answer.evidence.shape.is_some() || body.len() > enough {
                return Ok(answer);
            }
        }
        if json && let Ok(Value::Object(fields)) = serde_json::from_slice(&body) {
            answer.json = Some(fields);
        }
        Ok(answer)
    }

    pub fn error(&self) -> Option<&Map<String, Value>> {
        let error = self.json.as_ref()?.get("error")?.as_object()?;
        error.get("code")?.is_string().then_some(error)
    }

    pub fn wait_ms(&self) -> u64 {
        wait_ms(&self.headers, self.error())
    }
}

impl FirstParty<'_> {
    pub fn error(&self, error: &reqwest::Error) -> TransportError {
        TransportError::of(error, self.proxied)
    }
}

impl HttpClients {
    pub fn first_party(&self, url: &Url) -> Result<FirstParty<'_>, TransportError> {
        self.party(&self.first_party, url)
    }

    pub fn broker(&self, url: &Url) -> Result<FirstParty<'_>, TransportError> {
        self.party(&self.broker, url)
    }

    fn party<'a>(
        &'a self,
        outside: &'a Result<Client, TransportError>,
        url: &Url,
    ) -> Result<FirstParty<'a>, TransportError> {
        if url.scheme() == "http" && is_loopback(url) {
            return Ok(FirstParty {
                client: self.own_server()?,
                proxied: false,
            });
        }
        Ok(FirstParty {
            client: outside.as_ref().map_err(|error| *error)?,
            proxied: proxy_for(url)?.is_some(),
        })
    }
}

pub fn media_type(headers: &HeaderMap) -> String {
    let named = headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok());
    let kind = named.unwrap_or_default().split(';').next();
    kind.unwrap_or_default().trim().to_ascii_lowercase()
}

pub fn wait_ms(headers: &HeaderMap, error: Option<&Map<String, Value>>) -> u64 {
    let named = error
        .filter(|error| error.get("code").is_some_and(|code| code == "rate_limited"))
        .filter(|error| error.get("class").is_some_and(|class| class == "retryable"))
        .and_then(|error| error.get("retry_after_ms")?.as_f64())
        .filter(|wait| *wait > 0.0 && *wait <= DAY_MS)
        .map(|wait| wait.max(1000.0) as u64);
    let header = || {
        let seconds = headers.get(RETRY_AFTER)?.to_str().ok()?;
        let digits = seconds.len() <= 5 && seconds.bytes().all(|byte| byte.is_ascii_digit());
        let seconds: u64 = seconds.parse().ok().filter(|_| digits)?;
        (1..=86_400).contains(&seconds).then_some(seconds * 1000)
    };
    named.or_else(header).unwrap_or(USUAL_WAIT_MS)
}

pub fn first_party_origin(address: &str, loopback: bool) -> Option<Url> {
    let address = address.trim();
    if address.contains(|next: char| next <= ' ' || matches!(next, '\\' | '?' | '#' | '@')) {
        return None;
    }
    let url = Url::parse(address).ok()?;
    let reachable = match url.scheme() {
        "https" => url.host().is_some(),
        "http" => loopback && is_loopback(&url),
        _ => false,
    };
    (reachable && url.path() == "/" && url.port() != Some(0)).then_some(url)
}

fn is_loopback(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(host)) => host.is_loopback() && host.octets() == [127, 0, 0, 1],
        Some(Host::Ipv6(host)) => host.is_loopback(),
        _ => false,
    }
}

fn is_ray(text: &str) -> bool {
    let (id, place) = text.split_at_checked(16).unwrap_or_default();
    let place = place.as_bytes();
    id.len() == 16
        && id.bytes().all(|byte| byte.is_ascii_hexdigit())
        && (place.is_empty()
            || place.len() == 4
                && place[0] == b'-'
                && place[1..].iter().all(u8::is_ascii_uppercase))
}

fn starts_html(body: &[u8]) -> bool {
    let body = body.strip_prefix(b"\xef\xbb\xbf").unwrap_or(body);
    let body = body.trim_ascii_start().to_ascii_lowercase();
    if let Some(rest) = body.strip_prefix(b"<!doctype") {
        let named = rest.trim_ascii_start();
        return named.len() < rest.len()
            && named.strip_prefix(b"html").is_some_and(|after| {
                after
                    .first()
                    .is_none_or(|next| !next.is_ascii_alphanumeric() && *next != b'_')
            });
    }
    [&b"<html"[..], b"<head", b"<body", b"<title"]
        .iter()
        .filter_map(|tag| body.strip_prefix(*tag))
        .any(|after| {
            after
                .first()
                .is_some_and(|next| next.is_ascii_whitespace() || matches!(next, b'>' | b'/'))
        })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn headers(fields: &[(&'static str, &'static str)]) -> HeaderMap {
        let fields = fields.iter();
        fields
            .map(|(name, value)| (name.parse().unwrap(), value.parse().unwrap()))
            .collect()
    }

    #[test]
    fn a_page_in_place_of_an_answer_is_told_apart() {
        let shape = |fields: &[_], body: &str| Evidence::of(&headers(fields), body.as_bytes());
        let plain = [("content-type", "text/plain")];
        for (body, page) in [
            ("\u{feff} <!DOCTYPE  html>", true),
            ("<HTML lang=en>", true),
            ("<title>", true),
            ("<htmlx>", false),
            ("<!doctypehtml>", false),
            ("{\"html\":1}", false),
        ] {
            assert_eq!(shape(&plain, body).shape.is_some(), page, "{body}");
        }
        let challenge = [
            ("cf-mitigated", " Challenge"),
            ("cf-ray", "0123456789abcdef-ICN"),
        ];
        let seen = shape(&challenge, "");
        assert_eq!(seen.shape, Some(Shape::EdgeChallenge));
        assert_eq!(seen.ray.as_deref(), Some("0123456789abcdef-ICN"));
        assert_eq!(shape(&[("cf-ray", "PRIVATE")], "").ray, None);
    }

    #[test]
    fn a_refusal_names_how_long_to_wait() {
        let error = |wait: Value| json!({ "code": "rate_limited", "class": "retryable", "retry_after_ms": wait });
        for (error, header, expected) in [
            (error(json!(45_000)), "7", 45_000),
            (error(json!(12.5)), "7", 1_000),
            (error(json!(86_400_001)), "7", 7_000),
            (
                json!({ "code": "other", "retry_after_ms": 5_000 }),
                "86401",
                30_000,
            ),
            (error(json!(true)), "+5", 30_000),
        ] {
            let headers = headers(&[("retry-after", header)]);
            assert_eq!(wait_ms(&headers, error.as_object()), expected, "{error}");
        }
    }

    #[test]
    fn only_https_or_an_allowed_loopback_is_a_first_party() {
        let origin = |address, loopback| first_party_origin(address, loopback).map(String::from);
        assert_eq!(
            origin(" https://broker.example ", false).as_deref(),
            Some("https://broker.example/")
        );
        assert!(origin("http://127.0.0.1:8787", true).is_some());
        assert!(origin("http://[::1]:8787/", true).is_some());
        for address in [
            "http://127.0.0.1:8787",
            "http://broker.example",
            "https://user@broker.example",
            "https://broker.example/v1",
            "https://broker.example?",
            "https://broker.example:0",
            "https:\\\\broker.example",
            "",
        ] {
            assert_eq!(origin(address, false), None, "{address}");
        }
        assert_eq!(origin("http://localhost:8787", true), None);
    }
}
