use std::time::Duration;

use futures_util::stream::{SplitSink, SplitStream};
use futures_util::{SinkExt, StreamExt};
use reqwest::Client;
use reqwest::header::HeaderMap;
use reqwest_websocket::{Bytes, CloseCode, Error, Message, Upgrade, WebSocket};
use tokio::time::Instant;
use url::Url;

use crate::{TransportError, proxy_for};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Frame {
    Text(String),
    Binary(Bytes),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Closed {
    pub code: Option<u16>,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SocketError {
    Refused { status: u16, body: String },
    Transport(TransportError),
    Closed(Closed),
}

pub struct Socket {
    pub sender: Sender,
    pub listener: Listener,
}

pub struct Sender(SplitSink<WebSocket, Message>);

pub struct Listener {
    stream: SplitStream<WebSocket>,
    heard: Instant,
}

impl From<Error> for SocketError {
    fn from(error: Error) -> Self {
        Self::Transport(match error {
            Error::Reqwest(error) => TransportError::of(&error, false),
            _ => TransportError::Network,
        })
    }
}

impl Socket {
    pub async fn connect(
        client: &Client,
        url: &Url,
        headers: HeaderMap,
        within: Duration,
    ) -> Result<Self, SocketError> {
        let connecting = async {
            let response = client
                .get(url.clone())
                .headers(headers)
                .upgrade()
                .send()
                .await
                .map_err(|error| match error {
                    Error::Reqwest(error) => {
                        SocketError::Transport(TransportError::of(&error, proxied(url)))
                    }
                    error => error.into(),
                })?;
            let status = response.status().as_u16();
            if status != 101 {
                let body = response.into_inner().text().await.unwrap_or_default();
                return Err(SocketError::Refused { status, body });
            }
            Ok(response.into_websocket().await?)
        };
        let socket = tokio::time::timeout(within, connecting)
            .await
            .map_err(|_| SocketError::Transport(TransportError::Timeout))??;
        let (sender, listener) = socket.split();
        Ok(Self {
            sender: Sender(sender),
            listener: Listener {
                stream: listener,
                heard: Instant::now(),
            },
        })
    }
}

fn proxied(url: &Url) -> bool {
    let mut target = url.clone();
    let scheme = match url.scheme() {
        "wss" => "https",
        "ws" => "http",
        other => other,
    }
    .to_owned();
    target.set_scheme(&scheme).is_ok() && proxy_for(&target).is_ok_and(|proxy| proxy.is_some())
}

impl Sender {
    pub async fn text(&mut self, text: String) -> Result<(), SocketError> {
        Ok(self.0.send(Message::Text(text)).await?)
    }

    pub async fn binary(&mut self, bytes: impl Into<Bytes>) -> Result<(), SocketError> {
        Ok(self.0.send(Message::Binary(bytes.into())).await?)
    }

    pub async fn ping(&mut self) -> Result<(), SocketError> {
        Ok(self.0.send(Message::Ping(Bytes::new())).await?)
    }

    pub async fn close(&mut self, code: u16) -> Result<(), SocketError> {
        let message = Message::Close {
            code: CloseCode::from(code),
            reason: String::new(),
        };
        self.0.send(message).await?;
        Ok(self.0.close().await?)
    }
}

impl Listener {
    pub fn last_heard(&self) -> Instant {
        self.heard
    }

    pub async fn next(&mut self) -> Result<Frame, SocketError> {
        loop {
            let message = self.stream.next().await;
            self.heard = Instant::now();
            match message {
                Some(Ok(Message::Text(text))) => return Ok(Frame::Text(text)),
                Some(Ok(Message::Binary(bytes))) => return Ok(Frame::Binary(bytes)),
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                Some(Ok(Message::Close { code, reason })) => {
                    return Err(SocketError::Closed(Closed {
                        code: Some(code.into()),
                        reason,
                    }));
                }
                Some(Err(error)) => return Err(error.into()),
                None => {
                    return Err(SocketError::Closed(Closed {
                        code: None,
                        reason: String::new(),
                    }));
                }
            }
        }
    }
}
