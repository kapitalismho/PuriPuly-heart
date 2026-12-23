mod route;
mod secret;
mod socket;

use std::error::Error;
use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use reqwest::{Client, Proxy, redirect};

pub use route::proxy_for;
pub use secret::Secret;
pub use socket::{Closed, Frame, Listener, Sender, Socket, SocketError};

const IDLE_CONNECTION: Duration = Duration::from_secs(45);
const USER_AGENT: &str = concat!("PuriPulyHeart/", env!("CARGO_PKG_VERSION"));

#[derive(Clone)]
pub struct HttpClients {
    outside: Result<Client, TransportError>,
    nearby: Result<Client, TransportError>,
    own_server: Result<Client, TransportError>,
    extension: Result<Client, TransportError>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportError {
    Timeout,
    Tls,
    Proxy,
    Network,
    Misconfigured(&'static str),
}

impl TransportError {
    pub fn reason(self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::Tls => "tls",
            Self::Proxy => "proxy",
            Self::Network => "network",
            Self::Misconfigured(reason) => reason,
        }
    }

    pub fn of(error: &reqwest::Error, through_proxy: bool) -> Self {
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

impl From<TransportError> for Failure {
    fn from(error: TransportError) -> Self {
        Failure::new(
            "network",
            "connect",
            error.reason(),
            FailureCategory::Configuration,
        )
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
                    builder.proxy(Proxy::custom(|url| route::proxy_for(url).ok().flatten()))
                } else {
                    builder
                };
                builder
                    .build()
                    .map_err(|_| TransportError::Misconfigured(route::INVALID_TLS))
            };
        Self {
            outside: build(route::environment_trust(), seconds(30), seconds(30), true),
            nearby: build(route::system_trust(), seconds(5), seconds(30), false),
            own_server: build(route::system_trust(), seconds(5), seconds(120), false),
            extension: build(route::system_trust(), seconds(10), seconds(10), false),
        }
    }

    pub fn outside(&self) -> Result<&Client, TransportError> {
        self.outside.as_ref().map_err(|error| *error)
    }

    pub fn nearby(&self) -> Result<&Client, TransportError> {
        self.nearby.as_ref().map_err(|error| *error)
    }

    pub fn own_server(&self) -> Result<&Client, TransportError> {
        self.own_server.as_ref().map_err(|error| *error)
    }

    pub fn extension(&self) -> Result<&Client, TransportError> {
        self.extension.as_ref().map_err(|error| *error)
    }
}
