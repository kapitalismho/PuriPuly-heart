use std::io;
use std::net::{Ipv4Addr, SocketAddr};
use std::time::Duration;

use http_body_util::{BodyExt, Empty};
use hyper::body::{Bytes, Incoming};
use hyper::client::conn::http1;
use hyper::header::{ACCEPT, HOST};
use hyper::{Request, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinSet;
use tokio::time::timeout;

use crate::parameters::{AVATAR_CHANGE_ADDRESS, MUTE_ADDRESS, Parameter};

pub const SERVICE_NAME: &str = "PuriPuly Heart";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(1);
const MAX_REQUEST_BYTES: usize = 8_192;
const ANSWER_TIMEOUT: Duration = Duration::from_millis(1_500);
const MAX_ANSWER_BYTES: usize = 4 * 1_024 * 1_024;

fn host_info(receive_port: u16) -> Value {
    json!({
        "NAME": SERVICE_NAME,
        "OSC_IP": Ipv4Addr::LOCALHOST,
        "OSC_PORT": receive_port,
        "OSC_TRANSPORT": "UDP",
        "EXTENSIONS": {"ACCESS": true, "VALUE": true},
    })
}

fn tree() -> Value {
    let mut parameters: Map<String, Value> = Parameter::ALL
        .into_iter()
        .map(|parameter| {
            let (kind, value) = if parameter.is_bool() {
                ("T", json!([false]))
            } else {
                ("i", json!([0]))
            };
            let node = json!({
                "FULL_PATH": parameter.address(),
                "ACCESS": 3,
                "TYPE": kind,
                "VALUE": value,
            });
            (parameter.name().to_owned(), node)
        })
        .collect();
    parameters.insert(
        "MuteSelf".to_owned(),
        json!({"FULL_PATH": MUTE_ADDRESS, "ACCESS": 2, "TYPE": "T"}),
    );
    json!({
        "FULL_PATH": "/",
        "ACCESS": 0,
        "CONTENTS": {
            "avatar": {
                "FULL_PATH": "/avatar",
                "ACCESS": 0,
                "CONTENTS": {
                    "change": {"FULL_PATH": AVATAR_CHANGE_ADDRESS, "ACCESS": 2, "TYPE": "s"},
                    "parameters": {
                        "FULL_PATH": "/avatar/parameters",
                        "ACCESS": 0,
                        "CONTENTS": parameters,
                    },
                },
            },
        },
    })
}

fn node(path: &str) -> Option<Value> {
    let path = path.trim_matches('/');
    let mut node = tree();
    if path.is_empty() {
        return Some(node);
    }
    for segment in path.split('/') {
        node = node.get_mut("CONTENTS")?.get_mut(segment)?.take();
    }
    Some(node)
}

pub fn respond(target: &str, receive_port: u16) -> (u16, Value) {
    let target = target.split('#').next().unwrap_or_default();
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let attributes: Vec<String> = query
        .split('&')
        .filter(|part| !part.is_empty())
        .map(|part| {
            part.split('=')
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase()
        })
        .collect();
    let found = |answer: fn(&Value) -> (u16, Value)| {
        node(path).map_or((404, json!({})), |node| answer(&node))
    };
    match attributes
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [] => found(|node| (200, node.clone())),
        ["host_info"] => (200, host_info(receive_port)),
        ["access"] => found(|node| (200, json!({"ACCESS": node["ACCESS"]}))),
        ["value"] => found(|node| {
            if node["ACCESS"]
                .as_u64()
                .is_some_and(|access| access & 1 == 0)
            {
                (204, json!({}))
            } else {
                (200, json!({"VALUE": node["VALUE"]}))
            }
        }),
        [_] => found(|_| (400, json!({}))),
        _ => (400, json!({})),
    }
}

fn response(status: u16, payload: &Value) -> Vec<u8> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        _ => "Not Found",
    };
    let body = if status == 204 {
        String::new()
    } else {
        payload.to_string()
    };
    format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

async fn answer(mut stream: TcpStream, receive_port: u16) -> io::Result<()> {
    let mut request = Vec::new();
    while !request.windows(4).any(|end| end == b"\r\n\r\n") {
        if request.len() > MAX_REQUEST_BYTES || stream.read_buf(&mut request).await? == 0 {
            return Ok(());
        }
    }
    let line = request
        .split(|byte| *byte == b'\n')
        .next()
        .unwrap_or_default();
    let line = String::from_utf8_lossy(line);
    let mut words = line.split_ascii_whitespace();
    let (status, payload) = match (words.next(), words.next()) {
        (Some(method), Some(target)) if method.eq_ignore_ascii_case("GET") => {
            respond(target, receive_port)
        }
        _ => (400, json!({})),
    };
    stream.write_all(&response(status, &payload)).await?;
    stream.shutdown().await
}

pub struct QueryServer {
    pub port: u16,
    listener: TcpListener,
    receive_port: u16,
    connections: JoinSet<()>,
}

impl QueryServer {
    pub async fn bind(receive_port: u16) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let port = listener.local_addr()?.port();
        Ok(Self {
            port,
            listener,
            receive_port,
            connections: JoinSet::new(),
        })
    }

    pub async fn serve(&mut self) {
        loop {
            tokio::select! {
                Ok((stream, _)) = self.listener.accept() => {
                    let receive_port = self.receive_port;
                    self.connections.spawn(async move {
                        let _ = timeout(REQUEST_TIMEOUT, answer(stream, receive_port)).await;
                    });
                }
                Some(_) = self.connections.join_next() => {}
            }
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum QueryError {
    #[error("no answer in time")]
    Timeout,
    #[error("connection failed")]
    Connection(#[from] io::Error),
    #[error("request failed")]
    Request(#[from] hyper::Error),
    #[error("answered with status {0}")]
    Status(StatusCode),
    #[error("answer is not a JSON object")]
    Shape,
}

pub async fn ask(server: SocketAddr, target: &str) -> Result<Map<String, Value>, QueryError> {
    let request = Request::get(target)
        .header(HOST, server.to_string())
        .header(ACCEPT, "*/*")
        .body(Empty::<Bytes>::new())
        .map_err(|_| QueryError::Shape)?;
    timeout(ANSWER_TIMEOUT, exchange(server, request))
        .await
        .map_err(|_| QueryError::Timeout)?
}

async fn exchange(
    server: SocketAddr,
    request: Request<Empty<Bytes>>,
) -> Result<Map<String, Value>, QueryError> {
    let stream = TcpStream::connect(server).await?;
    let (mut sender, connection) = http1::handshake(TokioIo::new(stream)).await?;
    let answer = async {
        let response = sender.send_request(request).await?;
        let status = response.status();
        if status.is_client_error() || status.is_server_error() {
            return Err(QueryError::Status(status));
        }
        if !status.is_success() {
            return Err(QueryError::Shape);
        }
        read(response.into_body()).await
    };
    let drive = async {
        let _ = connection.await;
        std::future::pending().await
    };
    tokio::select! {
        answer = answer => answer,
        never = drive => never,
    }
}

async fn read(mut answer: Incoming) -> Result<Map<String, Value>, QueryError> {
    let mut body = Vec::new();
    while let Some(frame) = answer.frame().await {
        if let Ok(chunk) = frame?.into_data() {
            if body.len() + chunk.len() > MAX_ANSWER_BYTES {
                return Err(QueryError::Shape);
            }
            body.extend_from_slice(&chunk);
        }
    }
    match serde_json::from_slice(&body) {
        Ok(Value::Object(answer)) => Ok(answer),
        _ => Err(QueryError::Shape),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn answered(answer: Vec<u8>) -> (Result<Map<String, Value>, QueryError>, String) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let server = listener.local_addr().unwrap();
        let game = async {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                stream.read_buf(&mut request).await.unwrap();
            }
            let _ = stream.write_all(&answer).await;
            (stream, String::from_utf8(request).unwrap())
        };
        let (result, (_stream, request)) = tokio::join!(ask(server, "/?HOST_INFO"), game);
        (result, request.replace(&server.to_string(), "server"))
    }

    #[tokio::test]
    async fn reads_answers_with_every_framing() {
        let object = Map::from_iter([("a".to_owned(), json!(1))]);
        for answer in [
            "HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\n{\"a\":1}",
            "HTTP/1.1 200 OK\r\nContent-Length: 7\r\nConnection: close\r\n\r\n{\"a\":1}",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\n{\"a\r\n4\r\n\":1}\r\n0\r\n\r\n",
        ] {
            let (result, request) = answered(answer.into()).await;
            assert_eq!(result.unwrap(), object, "{answer}");
            assert_eq!(
                request,
                "GET /?HOST_INFO HTTP/1.1\r\nhost: server\r\naccept: */*\r\n\r\n"
            );
        }
    }

    #[tokio::test]
    async fn refuses_everything_else() {
        let moved = "HTTP/1.1 302 Found\r\nLocation: /avatar\r\nContent-Length: 0\r\n\r\n";
        let list = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n[]";
        let missing = "HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\n\r\n{}";
        let broken = "HTTP/1.1 503 Busy\r\nContent-Length: 2\r\n\r\n{}";
        let length = MAX_ANSWER_BYTES + 1;
        let mut long = format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n").into_bytes();
        long.resize(long.len() + length, b' ');
        let shape = QueryError::Shape.to_string();
        for (answer, expected) in [
            (moved.into(), shape.as_str()),
            (list.into(), &shape),
            (missing.into(), "answered with status 404 Not Found"),
            (
                broken.into(),
                "answered with status 503 Service Unavailable",
            ),
            (long, &shape),
            (Vec::new(), "no answer in time"),
        ] {
            let (result, _) = answered(answer).await;
            assert_eq!(result.unwrap_err().to_string(), expected);
        }
    }
}
