use std::error::Error;
use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Method, Proxy, redirect};
use serde_json::Value;
use url::Url;

use crate::network;
use crate::service::Secret;
use crate::text;

const IDLE_CONNECTION: Duration = Duration::from_secs(45);
const USER_AGENT: &str = concat!("PuriPulyHeart/", env!("CARGO_PKG_VERSION"));

#[derive(Clone)]
pub struct HttpClients {
    outside: Result<Client, TransportError>,
    nearby: Result<Client, TransportError>,
    extension: Result<Client, TransportError>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reach {
    Outside,
    Nearby,
    Extension,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransportError {
    Timeout,
    Tls,
    Proxy,
    Network,
    Misconfigured(&'static str),
}

impl TransportError {
    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::Tls => "tls",
            Self::Proxy => "proxy",
            Self::Network => "network",
            Self::Misconfigured(reason) => reason,
        }
    }

    fn of(error: &reqwest::Error, through_proxy: bool) -> Self {
        let mut io = false;
        let mut source: Option<&(dyn Error + 'static)> = Some(error);
        while let Some(cause) = source {
            if is_tls(cause) {
                return Self::Tls;
            }
            io |= cause.is::<std::io::Error>();
            source = cause.source();
        }
        match () {
            () if error.is_timeout() => Self::Timeout,
            () if through_proxy && error.is_connect() && !io => Self::Proxy,
            () => Self::Network,
        }
    }
}

fn is_tls(error: &(dyn Error + 'static)) -> bool {
    let inner = error
        .downcast_ref::<std::io::Error>()
        .and_then(std::io::Error::get_ref);
    error.is::<rustls::Error>() || inner.is_some_and(|inner| is_tls(inner))
}

impl Default for HttpClients {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpClients {
    pub fn new() -> Self {
        let seconds = Duration::from_secs;
        let build =
            |trust: Result<rustls::ClientConfig, TransportError>, connect, read, proxied: bool| {
                let builder = Client::builder()
                    .tls_backend_preconfigured(trust?)
                    .http1_only()
                    .user_agent(USER_AGENT)
                    .redirect(redirect::Policy::none())
                    .referer(false)
                    .pool_idle_timeout(IDLE_CONNECTION)
                    .connect_timeout(connect)
                    .read_timeout(read)
                    .no_proxy();
                let builder = if proxied {
                    builder.proxy(Proxy::custom(|url| network::proxy_for(url).ok().flatten()))
                } else {
                    builder
                };
                builder
                    .build()
                    .map_err(|_| TransportError::Misconfigured(network::INVALID_TLS))
            };
        Self {
            outside: build(network::environment_trust(), seconds(30), seconds(30), true),
            nearby: build(network::system_trust(), seconds(5), seconds(30), false),
            extension: build(network::system_trust(), seconds(10), seconds(10), false),
        }
    }

    pub fn outside(&self) -> Result<&Client, Failure> {
        self.outside.as_ref().map_err(|error| {
            Failure::new(
                "network",
                "connect",
                error.reason(),
                FailureCategory::Configuration,
            )
        })
    }

    pub(crate) async fn exchange(&self, outgoing: Outgoing) -> Result<Incoming, TransportError> {
        let client = match outgoing.reach {
            Reach::Outside => self.outside.as_ref(),
            Reach::Nearby => self.nearby.as_ref(),
            Reach::Extension => self.extension.as_ref(),
        }
        .map_err(|error| *error)?;
        let proxied =
            outgoing.reach == Reach::Outside && network::proxy_for(&outgoing.url)?.is_some();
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
