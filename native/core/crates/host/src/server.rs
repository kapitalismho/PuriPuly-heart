use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use puripuly_messages::request::{
    MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, Method, Opening, OpeningError, Outcome, Request,
    RequestError, Response, Subscription, decode_opening,
};
use puripuly_messages::{Hello, Map, ProtocolError, ProtocolErrorCode, ServerMessage, to_line};
use serde_json::json;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::windows::named_pipe::NamedPipeServer;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::attendance::Via;
use crate::discover::{Answer, QUESTION};
use crate::host::{Inner, Working};
use crate::line::{Line, Lines, Wire};
use crate::ownership::Phase;
use crate::pipe;
use crate::session::{self, Client};

const FIRST_LINE: Duration = Duration::from_secs(30);
const WRITE: Duration = Duration::from_secs(5);
const LAST_EVENTS: Duration = Duration::from_millis(200);
const LAST_READ: Duration = Duration::from_secs(3);
const RETRY: Duration = Duration::from_millis(100);
const MOST_CONNECTIONS: usize = 64;

pub(crate) async fn accept(host: Arc<Inner>, mut listening: NamedPipeServer) {
    let mut connections = JoinSet::new();
    let places = Arc::new(Semaphore::new(MOST_CONNECTIONS));
    loop {
        while connections.try_join_next().is_some() {}
        if let Err(error) = listening.connect().await {
            log::warn!(
                "[Lifecycle] pipe_connect_failed winerror={:?}",
                error.raw_os_error()
            );
            if listening.disconnect().is_err() {
                tokio::time::sleep(RETRY).await;
            }
            continue;
        }
        let next = loop {
            match pipe::listen(&host.identity, false) {
                Ok(next) => break next,
                Err(error) => {
                    log::warn!(
                        "[Lifecycle] pipe_listen_failed winerror={:?}",
                        error.raw_os_error()
                    );
                    tokio::time::sleep(RETRY).await;
                }
            }
        };
        let connected = std::mem::replace(&mut listening, next);
        let place = places.clone().try_acquire_owned().ok();
        let host = host.clone();
        connections.spawn(async move {
            let (reader, writer) = tokio::io::split(connected);
            let mut wire = Wire::new(writer, Some(WRITE));
            if place.is_none() {
                let busy = RequestError::new("busy", "Too many local control connections");
                answer(&host, &mut wire, None, Outcome::Error(busy)).await;
                return;
            }
            serve(&host, Lines::new(reader), wire, Via::Pipe).await;
            drop(place);
        });
    }
}

pub(crate) async fn serve<R, W>(host: &Arc<Inner>, mut lines: Lines<R>, mut wire: Wire<W>, via: Via)
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let first = lines.next(MAX_REQUEST_BYTES);
    let first = match via {
        Via::Input => first.await,
        Via::Pipe => tokio::time::timeout(FIRST_LINE, first)
            .await
            .unwrap_or(Line::End),
    };
    let line = match first {
        Line::Text(line) => line,
        Line::End => return,
        Line::TooLong => {
            let error = too_large("request_too_large", "Control request");
            answer(host, &mut wire, None, Outcome::Error(error)).await;
            let _ = tokio::time::timeout(LAST_READ, lines.finish_line()).await;
            return;
        }
    };
    if line == QUESTION {
        let answer = Answer {
            instance_id: host.instance_id.clone(),
            settings_path: host.identity.settings.clone(),
            pid: std::process::id(),
            phase: *host.phase.borrow(),
        };
        let _ = wire.send(to_line(&answer)).await;
        return;
    }
    match decode_opening(line) {
        Ok(Opening::Client(hello)) => match refuse_client(host, &hello) {
            Some(code) => {
                let error = ServerMessage::from(ProtocolError::new(code));
                let _ = wire.send(to_line(&error)).await;
            }
            None => {
                let number = host.clients_seen.fetch_add(1, Ordering::Relaxed);
                let client = Client::new(number, hello);
                session::run(host, client, via, &mut lines, &mut wire).await;
            }
        },
        Err(OpeningError::Client(error)) => {
            let _ = wire.send(to_line(&ServerMessage::from(error))).await;
        }
        Ok(Opening::Request(request)) => handle(host, &mut lines, &mut wire, request).await,
        Err(OpeningError::Request { request_id, error }) => {
            answer(host, &mut wire, request_id, Outcome::Error(*error)).await;
        }
    }
}

fn refuse_client(host: &Inner, hello: &Hello) -> Option<ProtocolErrorCode> {
    if hello
        .instance_id
        .as_ref()
        .is_some_and(|id| *id != host.instance_id)
    {
        return Some(ProtocolErrorCode::StaleInstance);
    }
    match *host.phase.borrow() {
        Phase::Starting => Some(ProtocolErrorCode::ClientsUnavailable),
        Phase::Serving => None,
        Phase::Closing => Some(ProtocolErrorCode::Stopping),
    }
}

fn refuse_request(host: &Inner, request: &Request) -> Option<RequestError> {
    if request
        .instance_id
        .as_ref()
        .is_some_and(|id| *id != host.instance_id)
    {
        return Some(RequestError::new(
            "stale_instance",
            "Control instance changed; rediscover it",
        ));
    }
    match *host.phase.borrow() {
        Phase::Starting => Some(RequestError::new(
            "instance_unavailable",
            "Application is still starting",
        )),
        Phase::Serving => None,
        Phase::Closing => Some(RequestError::new(
            "shutting_down",
            "Application is shutting down",
        )),
    }
}

async fn handle<R, W>(host: &Inner, lines: &mut Lines<R>, wire: &mut Wire<W>, request: Request)
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let working = host.working();
    let id = request.request_id.clone();
    if let Some(error) = refuse_request(host, &request) {
        answer(host, wire, id, Outcome::Error(error)).await;
        return;
    }
    match request.method {
        Method::Subscribe(wanted) => {
            follow(host, lines, wire, id, wanted, working).await;
        }
        method => {
            let ends = matches!(&method, Method::Submit { name, .. } if name == "app.stop");
            let outcome = match host.handler().request(method).await {
                Ok(result) => Outcome::Result(result),
                Err(error) => Outcome::Error(error),
            };
            answer(host, wire, id, outcome).await;
            if ends {
                let _ = tokio::time::timeout(LAST_READ, lines.ended()).await;
            }
        }
    }
}

async fn follow<R, W>(
    host: &Inner,
    lines: &mut Lines<R>,
    wire: &mut Wire<W>,
    id: Option<String>,
    wanted: Subscription,
    working: Working,
) where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let topics = wanted.topics.clone();
    let mut events = match host.handler().follow(wanted).await {
        Ok(events) => events,
        Err(error) => {
            answer(host, wire, id, Outcome::Error(error)).await;
            return;
        }
    };
    let subscribed = Map::from_iter([("subscribed".to_owned(), json!(topics))]);
    if !answer(host, wire, id.clone(), Outcome::Result(subscribed)).await {
        return;
    }
    drop(working);
    let mut leaving = host.leaving.subscribe();
    let forward = async {
        loop {
            let goodbye = async {
                let _ = leaving.wait_for(|leaving| *leaving).await;
            };
            let event = tokio::select! {
                event = events.recv() => event,
                () = goodbye => {
                    tokio::time::timeout(LAST_EVENTS, events.recv()).await.unwrap_or_default()
                }
            };
            let Some(event) = event else {
                return;
            };
            if !answer(host, wire, id.clone(), Outcome::Event(event)).await {
                return;
            }
        }
    };
    tokio::select! {
        () = forward => {}
        () = lines.ended() => {}
    }
}

async fn answer<W: AsyncWrite + Unpin>(
    host: &Inner,
    wire: &mut Wire<W>,
    request_id: Option<String>,
    outcome: Outcome,
) -> bool {
    let mut response = Response {
        instance_id: host.instance_id.clone(),
        request_id,
        outcome,
    };
    let mut line = response.to_line();
    if line.len() >= MAX_RESPONSE_BYTES {
        response.outcome = Outcome::Error(too_large("response_too_large", "Control message"));
        line = response.to_line();
    }
    wire.send(line).await.is_ok()
}

fn too_large(code: &str, what: &str) -> RequestError {
    RequestError::new(code, format!("{what} exceeds the protocol limit"))
}
