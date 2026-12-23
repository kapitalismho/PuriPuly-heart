use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use reqwest::Method;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde_json::Value;
use url::Url;

use crate::text;
use puripuly_network::{HttpClients, Secret, TransportError, proxy_for};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reach {
    Outside,
    Nearby,
    Extension,
}

pub(crate) async fn exchange(
    clients: &HttpClients,
    outgoing: Outgoing,
) -> Result<Incoming, TransportError> {
    let client = match outgoing.reach {
        Reach::Outside => clients.outside(),
        Reach::Nearby => clients.nearby(),
        Reach::Extension => clients.extension(),
    }?;
    let proxied = outgoing.reach == Reach::Outside && proxy_for(&outgoing.url)?.is_some();
    let request = client
        .request(outgoing.method, outgoing.url)
        .headers(outgoing.headers)
        .body(outgoing.body);
    let exchange = async {
        let response = request.send().await?;
        let (status, headers) = (response.status().as_u16(), response.headers().clone());
        let body = response.bytes().await?.to_vec();
        Ok(Incoming {
            status,
            headers,
            body,
        })
    };
    let result = match outgoing.deadline {
        Some(deadline) => tokio::time::timeout(deadline, exchange)
            .await
            .map_err(|_| TransportError::Timeout)?,
        None => exchange.await,
    };
    result.map_err(|error: reqwest::Error| TransportError::of(&error, proxied))
}
#[derive(Clone, Debug)]
pub(crate) struct Outgoing {
    pub(crate) method: Method,
    pub(crate) url: Url,
    pub(crate) headers: HeaderMap,
    pub(crate) body: Vec<u8>,
    pub(crate) reach: Reach,
    pub(crate) deadline: Option<Duration>,
}

#[derive(Debug)]
pub(crate) struct Incoming {
    pub(crate) status: u16,
    pub(crate) headers: HeaderMap,
    pub(crate) body: Vec<u8>,
}

fn invalid(what: &str) -> Failure {
    Failure::new(
        "provider.llm",
        "translate",
        "provider.unknown",
        FailureCategory::Unknown,
    )
    .with("provider", "llm")
    .with("reason", what)
}

impl Outgoing {
    fn to(method: Method, url: &str) -> Result<Self, Failure> {
        Ok(Self {
            method,
            url: Url::parse(url).map_err(|_| invalid("invalid_url"))?,
            headers: HeaderMap::new(),
            body: Vec::new(),
            reach: Reach::Outside,
            deadline: None,
        })
    }

    pub(crate) fn get(url: &str) -> Result<Self, Failure> {
        Self::to(Method::GET, url)
    }

    pub(crate) fn post(url: &str) -> Result<Self, Failure> {
        Self::to(Method::POST, url)
    }

    pub(crate) fn json(url: &str, key: Option<&Secret>, body: &Value) -> Result<Self, Failure> {
        let outgoing = match key {
            Some(key) => Self::post(url)?.authorized(key)?,
            None => Self::post(url)?,
        };
        outgoing.with_body("application/json", text::json(body))
    }

    pub(crate) fn authorized(mut self, key: &Secret) -> Result<Self, Failure> {
        let mut value = HeaderValue::from_str(&format!("Bearer {}", key.expose()))
            .map_err(|_| invalid("invalid_credential"))?;
        value.set_sensitive(true);
        self.headers.insert(AUTHORIZATION, value);
        Ok(self)
    }

    pub(crate) fn with_header(mut self, name: &str, value: &str) -> Result<Self, Failure> {
        let name = HeaderName::try_from(name).map_err(|_| invalid("invalid_header"))?;
        let value = HeaderValue::try_from(value)
            .ok()
            .filter(|_| value.is_ascii())
            .ok_or_else(|| invalid("invalid_header"))?;
        self.headers.append(name, value);
        Ok(self)
    }

    pub(crate) fn with_body(
        mut self,
        content_type: &'static str,
        body: Vec<u8>,
    ) -> Result<Self, Failure> {
        self.headers
            .entry(CONTENT_TYPE)
            .or_insert(HeaderValue::from_static(content_type));
        self.body = body;
        Ok(self)
    }

    pub(crate) fn through(self, reach: Reach) -> Self {
        Self { reach, ..self }
    }

    pub(crate) fn within(self, deadline: Duration) -> Self {
        Self {
            deadline: Some(deadline),
            ..self
        }
    }
}
