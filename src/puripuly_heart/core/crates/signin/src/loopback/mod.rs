mod page;

use std::convert::Infallible;
use std::io;
use std::net::{Ipv4Addr, SocketAddr};
use std::os::windows::io::AsRawSocket;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use http_body_util::Full;
use hyper::body::{Bytes, Incoming};
use hyper::header::{CACHE_CONTROL, CONTENT_TYPE};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio::net::{TcpListener, TcpSocket};
use tokio::sync::oneshot;
use url::form_urlencoded;
use windows::Win32::Networking::WinSock::{SO_EXCLUSIVEADDRUSE, SOCKET, SOL_SOCKET, setsockopt};

const EXCHANGE: Duration = Duration::from_secs(10);
const BACKLOG: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Service {
    ChatGpt,
    Discord,
    OpenRouter,
}

pub struct Loopback {
    service: Service,
    listener: TcpListener,
    port: u16,
    page: Bytes,
}

#[derive(Clone, PartialEq, Eq)]
pub struct Return {
    pub answer: Result<String, String>,
    pub client_id: Option<String>,
}

struct Expected {
    service: Service,
    state: String,
    page: Bytes,
    waiting: Mutex<Option<oneshot::Sender<Return>>>,
}

impl Service {
    fn ports(self) -> &'static [u16] {
        match self {
            Self::ChatGpt => &[1455, 1456, 1457, 0],
            Self::Discord => &[62187, 62188, 62189],
            Self::OpenRouter => &[3000],
        }
    }

    fn path(self) -> &'static str {
        match self {
            Self::ChatGpt => "/auth/callback",
            Self::Discord => "/discord/callback",
            Self::OpenRouter => "/callback",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::ChatGpt => "chatgpt",
            Self::Discord => "discord",
            Self::OpenRouter => "openrouter",
        }
    }

    fn refusal(self, query: &str) -> &'static str {
        let has = |name: &str| {
            form_urlencoded::parse(query.as_bytes())
                .any(|(key, value)| key == name && !value.is_empty())
        };
        if !has("code") && !has("error") {
            "no_answer"
        } else if !has("state") {
            "no_state"
        } else {
            "other_state"
        }
    }

    fn returned(self, query: &str, state: &str) -> Option<Return> {
        let values = |name: &'static str| {
            form_urlencoded::parse(query.as_bytes())
                .filter(move |(key, _)| key == name)
                .map(|(_, value)| value.into_owned())
        };
        let single = |name| {
            let mut values = values(name);
            values
                .next()
                .filter(|value| !value.is_empty() && values.next().is_none())
        };
        let answer = match (single("code"), single("error")) {
            (Some(code), None) => Ok(code),
            (None, Some(error)) => Err(error),
            _ => return None,
        };
        (single("state")? == state).then(|| Return {
            answer,
            client_id: single("client_id"),
        })
    }
}

impl Loopback {
    pub fn bind(service: Service, locale: &str) -> io::Result<Self> {
        Self::bind_first(service, service.ports(), locale)
    }

    fn bind_first(service: Service, ports: &[u16], locale: &str) -> io::Result<Self> {
        let mut refused = None;
        for port in ports {
            match exclusive(*port) {
                Ok(listener) => {
                    return Ok(Self {
                        service,
                        port: listener.local_addr()?.port(),
                        listener,
                        page: page::render(locale).into(),
                    });
                }
                Err(error) => refused = Some(error),
            }
        }
        Err(refused.unwrap_or_else(|| io::ErrorKind::AddrNotAvailable.into()))
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn redirect_uri(&self) -> String {
        format!("http://127.0.0.1:{}{}", self.port, self.service.path())
    }

    pub async fn wait(self, state: &str) -> Return {
        let (answer, mut answered) = oneshot::channel();
        let expected = Arc::new(Expected {
            service: self.service,
            state: state.to_owned(),
            page: self.page,
            waiting: Mutex::new(Some(answer)),
        });
        loop {
            let accepted = tokio::select! {
                biased;
                Ok(returned) = &mut answered => return returned,
                accepted = self.listener.accept() => accepted,
            };
            let Ok((stream, _)) = accepted else {
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            };
            let expected = Arc::clone(&expected);
            tokio::spawn(async move {
                let answering = service_fn(|request| {
                    let response = expected.respond(&request);
                    async { Ok::<_, Infallible>(response) }
                });
                let connection = http1::Builder::new()
                    .keep_alive(false)
                    .serve_connection(TokioIo::new(stream), answering);
                let _ = tokio::time::timeout(EXCHANGE, connection).await;
            });
        }
    }
}

impl Expected {
    fn respond(&self, request: &Request<Incoming>) -> Response<Full<Bytes>> {
        if request.method() != Method::GET {
            return empty(StatusCode::NOT_IMPLEMENTED);
        }
        if request.uri().path() != self.service.path() {
            return empty(StatusCode::NOT_FOUND);
        }
        let query = request.uri().query().unwrap_or_default();
        let Some(returned) = self.service.returned(query, &self.state) else {
            log::warn!(
                "[SignIn] return refused service={} reason={}",
                self.service.as_str(),
                self.service.refusal(query)
            );
            return empty(StatusCode::BAD_REQUEST);
        };
        let refused = returned.answer.is_err();
        let mut waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        if waiting
            .take()
            .is_none_or(|waiting| waiting.send(returned).is_err())
        {
            return empty(StatusCode::BAD_REQUEST);
        }
        if refused {
            return empty(StatusCode::NO_CONTENT);
        }
        Response::builder()
            .header(CONTENT_TYPE, "text/html; charset=utf-8")
            .header(CACHE_CONTROL, "no-store")
            .body(Full::new(self.page.clone()))
            .expect("the headers are valid")
    }
}

fn empty(status: StatusCode) -> Response<Full<Bytes>> {
    let mut response = Response::new(Full::default());
    *response.status_mut() = status;
    response
}

fn exclusive(port: u16) -> io::Result<TcpListener> {
    let socket = TcpSocket::new_v4()?;
    let on = 1_i32.to_ne_bytes();
    let result = unsafe {
        setsockopt(
            SOCKET(socket.as_raw_socket() as usize),
            SOL_SOCKET,
            SO_EXCLUSIVEADDRUSE,
            Some(&on),
        )
    };
    if result != 0 {
        return Err(io::Error::last_os_error());
    }
    socket.bind(SocketAddr::from((Ipv4Addr::LOCALHOST, port)))?;
    socket.listen(BACKLOG)
}

#[cfg(test)]
mod tests;
