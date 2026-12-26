mod answer;
pub mod first_party;
mod route;
mod secret;
mod socket;

use std::error::Error;
use std::io;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use reqwest::{Client, ClientBuilder, Proxy, redirect};
use rustls::ClientConfig;
use url::Url;

use route::Proxies;

pub use answer::Answer;
pub use route::proxy_for;
pub use secret::Secret;
pub use socket::{Closed, Frame, Listener, Sender, Socket, SocketError};

const IDLE_CONNECTION: Duration = Duration::from_secs(45);
const USER_AGENT: &str = concat!("PuriPulyHeart/", env!("CARGO_PKG_VERSION"));

#[derive(Clone)]
pub struct HttpClients {
    outside: Arc<Outside>,
    sockets: Arc<Outside>,
    first_party: Arc<Outside>,
    broker: Arc<Outside>,
    nearby: Result<Client, TransportError>,
    own_server: Result<Client, TransportError>,
    photo_server: Result<Client, TransportError>,
    extension: Result<Client, TransportError>,
}

type Settings = Arc<dyn Fn() -> Proxies + Send + Sync>;

struct Outside {
    settings: Settings,
    build: Box<dyn Fn() -> Result<Client, TransportError> + Send + Sync>,
    first: Pool,
}

struct Pool {
    proxies: Proxies,
    client: Result<Client, TransportError>,
    next: OnceLock<Box<Pool>>,
}

impl Outside {
    fn new(
        settings: Settings,
        build: impl Fn() -> Result<Client, TransportError> + Send + Sync + 'static,
    ) -> Self {
        let first = Pool {
            proxies: settings(),
            client: build(),
            next: OnceLock::new(),
        };
        Self {
            settings,
            build: Box::new(build),
            first,
        }
    }

    fn client(&self) -> Result<&Client, TransportError> {
        let proxies = (self.settings)();
        let mut pool = &self.first;
        while pool.proxies != proxies {
            pool = pool.next.get_or_init(|| {
                Box::new(Pool {
                    proxies: proxies.clone(),
                    client: (self.build)(),
                    next: OnceLock::new(),
                })
            });
        }
        pool.client.as_ref().map_err(|error| *error)
    }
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
        Self::toward(error.url(), error, through_proxy)
    }

    fn toward(target: Option<&Url>, error: &reqwest::Error, through_proxy: bool) -> Self {
        let mut io = None;
        let mut source: Option<&(dyn Error + 'static)> = Some(error);
        while let Some(cause) = source {
            if is_tls(cause) {
                return Self::Tls;
            }
            io = io.or(cause.downcast_ref::<io::Error>().map(io::Error::kind));
            source = cause.source();
        }
        if io == Some(io::ErrorKind::AddrNotAvailable)
            && let Some(Err(unusable)) = target.map(proxy_for)
        {
            return unusable;
        }
        match () {
            () if error.is_timeout() => Self::Timeout,
            () if through_proxy && error.is_connect() && io.is_none() => Self::Proxy,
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
        .downcast_ref::<io::Error>()
        .and_then(io::Error::get_ref);
    error.is::<rustls::Error>() || inner.is_some_and(|inner| is_tls(inner))
}

fn builder(trust: ClientConfig, connect: Duration, read: Duration) -> ClientBuilder {
    Client::builder()
        .tls_backend_preconfigured(trust)
        .http1_only()
        .user_agent(USER_AGENT)
        .redirect(redirect::Policy::none())
        .referer(false)
        .pool_idle_timeout(IDLE_CONNECTION)
        .connect_timeout(connect)
        .read_timeout(read)
        .no_proxy()
}

fn finished(builder: ClientBuilder) -> Result<Client, TransportError> {
    let client = builder.build();
    client.map_err(|_| TransportError::Misconfigured(route::INVALID_TLS))
}

impl Default for HttpClients {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpClients {
    pub fn new() -> Self {
        Self::following(Arc::new(Proxies::now))
    }

    fn following(settings: Settings) -> Self {
        let seconds = Duration::from_secs;
        let trusted = route::environment_trust();
        let through = |door: fn(&Proxies, &Url) -> Option<Url>, connect, read| {
            let (trust, now) = (trusted.clone(), Arc::clone(&settings));
            let build = move || {
                let now = Arc::clone(&now);
                let proxy = Proxy::custom(move |url| door(&now(), url));
                finished(builder(trust.clone()?, connect, read).proxy(proxy))
            };
            Arc::new(Outside::new(Arc::clone(&settings), build))
        };
        let outside = |connect, read| through(Proxies::door_to, connect, read);
        let direct = |connect, read| finished(builder(route::system_trust()?, connect, read));
        Self {
            outside: outside(seconds(30), seconds(30)),
            sockets: through(Proxies::socket_door_to, seconds(30), seconds(30)),
            first_party: outside(seconds(20), seconds(240)),
            broker: outside(seconds(10), seconds(60)),
            nearby: direct(seconds(5), seconds(30)),
            own_server: direct(seconds(5), seconds(120)),
            photo_server: direct(seconds(20), seconds(300)),
            extension: direct(seconds(10), seconds(10)),
        }
    }

    pub fn outside(&self) -> Result<&Client, TransportError> {
        self.outside.client()
    }

    pub fn sockets(&self) -> Result<&Client, TransportError> {
        self.sockets.client()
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
    use std::sync::Mutex;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::time::timeout;

    use super::*;

    async fn head(stream: &mut TcpStream) -> Vec<u8> {
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            head.push(stream.read_u8().await.unwrap());
        }
        head
    }

    async fn listening() -> (TcpListener, String) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        (listener, address)
    }

    async fn ask(http: &HttpClients, url: &str) {
        let answer = http.outside().unwrap().get(url).send().await.unwrap();
        assert_eq!(answer.text().await.unwrap(), "ok");
    }

    async fn answer(stream: &mut TcpStream) -> String {
        let asked = head(stream).await;
        let answer = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok";
        stream.write_all(answer).await.unwrap();
        String::from_utf8(asked).unwrap()
    }

    #[tokio::test]
    async fn a_tunnel_the_proxy_does_not_open_is_a_proxy_error() {
        let (listener, address) = listening().await;
        let client = Client::builder()
            .tls_backend_preconfigured(route::system_trust().unwrap())
            .proxy(Proxy::all(format!("http://{address}")).unwrap())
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
                let asked = head(&mut stream).await;
                assert!(asked.starts_with(b"CONNECT service.test:443 "));
                stream.write_all(answer.as_bytes()).await.unwrap();
            };
            let asking = client.get("https://service.test/").send();
            let (answered, ()) = tokio::join!(asking, refusing);
            let error = TransportError::of(&answered.unwrap_err(), true);
            assert_eq!(error, TransportError::Proxy, "{answer:?}");
        }
    }

    #[tokio::test]
    async fn a_changed_windows_proxy_applies_to_the_next_request() {
        const URL: &str = "http://service.test/";
        let (first, first_address) = listening().await;
        let (second, second_address) = listening().await;
        let windows = Arc::new(Mutex::new(first_address.clone()));
        let now = Arc::clone(&windows);
        let http =
            HttpClients::following(Arc::new(move || Proxies::of_windows(&now.lock().unwrap())));
        let change = |server: &str| server.clone_into(&mut windows.lock().unwrap());
        let through = async |listener: &TcpListener| {
            let (mut stream, _) = listener.accept().await.unwrap();
            assert!(
                answer(&mut stream)
                    .await
                    .starts_with("GET http://service.test/ ")
            );
            stream
        };

        let ((), mut to_first) = tokio::join!(ask(&http, URL), through(&first));
        change(&second_address);
        let moved = async { tokio::join!(ask(&http, URL), through(&second)) };
        let ((), mut to_second) = timeout(Duration::from_secs(5), moved)
            .await
            .expect("the old proxy was asked again");
        change(&first_address);
        tokio::join!(ask(&http, URL), answer(&mut to_first));

        change("socks=127.0.0.1:1");
        let refused = http.outside().unwrap().get(URL).send().await;
        assert!(refused.unwrap_err().is_connect());
        change(&second_address);
        tokio::join!(ask(&http, URL), answer(&mut to_second));
    }

    #[tokio::test]
    async fn a_connection_is_kept_through_a_pause_in_the_conversation() {
        let (listener, address) = listening().await;
        let http = HttpClients::following(Arc::new(|| Proxies::of_windows("")));
        let url = format!("http://{address}/");
        let first = async {
            let (mut stream, _) = listener.accept().await.unwrap();
            answer(&mut stream).await;
            stream
        };
        let ((), mut kept) = tokio::join!(ask(&http, &url), first);
        for (pause, stays) in [(40, true), (50, false)] {
            tokio::time::pause();
            tokio::time::advance(Duration::from_secs(pause)).await;
            tokio::time::resume();
            let asking = ask(&http, &url);
            let answering = async {
                tokio::select! {
                    asked = listener.accept() => {
                        answer(&mut asked.unwrap().0).await;
                        false
                    }
                    _ = kept.readable(), if stays => {
                        answer(&mut kept).await;
                        true
                    }
                }
            };
            let ((), reused) = tokio::join!(asking, answering);
            assert_eq!(reused, stays, "{pause} s");
        }
    }
}
