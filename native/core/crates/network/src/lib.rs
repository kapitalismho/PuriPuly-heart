mod answer;
pub mod first_party;
mod route;
mod secret;
mod socket;

use std::error::Error;
use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use reqwest::{Client, Proxy, redirect};

pub use answer::Answer;
pub use route::proxy_for;
pub use secret::Secret;
pub use socket::{Closed, Frame, Listener, Sender, Socket, SocketError};

const IDLE_CONNECTION: Duration = Duration::from_secs(45);
const USER_AGENT: &str = concat!("PuriPulyHeart/", env!("CARGO_PKG_VERSION"));

#[derive(Clone)]
pub struct HttpClients {
    outside: Result<Client, TransportError>,
    first_party: Result<Client, TransportError>,
    broker: Result<Client, TransportError>,
    nearby: Result<Client, TransportError>,
    own_server: Result<Client, TransportError>,
    photo_server: Result<Client, TransportError>,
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
            first_party: build(route::environment_trust(), seconds(20), seconds(240), true),
            broker: build(route::environment_trust(), seconds(10), seconds(60), true),
            nearby: build(route::system_trust(), seconds(5), seconds(30), false),
            own_server: build(route::system_trust(), seconds(5), seconds(120), false),
            photo_server: build(route::system_trust(), seconds(20), seconds(300), false),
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

    pub fn photo_server(&self) -> Result<&Client, TransportError> {
        self.photo_server.as_ref().map_err(|error| *error)
    }

    pub fn extension(&self) -> Result<&Client, TransportError> {
        self.extension.as_ref().map_err(|error| *error)
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn a_tunnel_the_proxy_does_not_open_is_a_proxy_error() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy = format!("http://{}", listener.local_addr().unwrap());
        let client = Client::builder()
            .tls_backend_preconfigured(route::system_trust().unwrap())
            .proxy(Proxy::all(proxy).unwrap())
            .build()
            .unwrap();
        for answer in [
            "HTTP/1.1 502 Bad Gateway\r\n\r\n",
            "HTTP/1.1 503 Service Unavailable\r\n\r\n",
            "HTTP/1.1 504 Gateway Timeout\r\n\r\n",
            "HTTP/1.1 407 Proxy Authentication Required\r\n\r\n",
            "",
        ] {
            let refusing = async {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut asked = Vec::new();
                while !asked.ends_with(b"\r\n\r\n") {
                    asked.push(stream.read_u8().await.unwrap());
                }
                assert!(asked.starts_with(b"CONNECT service.test:443 "));
                stream.write_all(answer.as_bytes()).await.unwrap();
            };
            let asking = client.get("https://service.test/").send();
            let (answered, ()) = tokio::join!(asking, refusing);
            let error = TransportError::of(&answered.unwrap_err(), true);
            assert_eq!(error, TransportError::Proxy, "{answer:?}");
        }
    }
}
