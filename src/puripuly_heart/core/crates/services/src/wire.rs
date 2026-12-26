use std::collections::VecDeque;
use std::future::poll_fn;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use puripuly_network::{Closed, Frame, Socket, SocketError, TransportError};
use reqwest::Client;
use reqwest::header::HeaderMap;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::time::{Instant, sleep_until, timeout};
use url::Url;

#[cfg(test)]
mod tests;

pub(crate) const PINGS: Duration = Duration::from_secs(20);
const WRITING: Duration = Duration::from_secs(5);
const LAST_WORDS: Duration = Duration::from_millis(250);
const NORMAL: u16 = 1000;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum WireEvent {
    Opened,
    Refused(SocketError),
    Said,
    Heard(Frame),
    Lost { writing: bool, error: SocketError },
    Gone,
}

enum Order {
    Say(Frame),
    Close(u16),
}

pub(crate) struct Line {
    pub client: Client,
    pub headers: HeaderMap,
    pub within: Duration,
    pub farewell: Duration,
    pub pings: Option<Duration>,
}

pub(crate) struct Wire {
    orders: UnboundedSender<Order>,
    events: UnboundedReceiver<WireEvent>,
}

impl Wire {
    pub(crate) fn open(line: &Line, url: Url) -> Self {
        let (orders, wanted) = unbounded_channel();
        let (told, events) = unbounded_channel();
        let (client, headers) = (line.client.clone(), line.headers.clone());
        let (within, farewell, pings) = (line.within, line.farewell, line.pings);
        tokio::spawn(async move {
            let connecting = Socket::connect(&client, &url, headers, within);
            serve(connecting, wanted, farewell, pings, &told).await;
            let _ = told.send(WireEvent::Gone);
        });
        Self { orders, events }
    }

    pub(crate) fn say(&self, frame: Frame) {
        let _ = self.orders.send(Order::Say(frame));
    }

    pub(crate) fn close(&self, code: u16) {
        let _ = self.orders.send(Order::Close(code));
    }

    pub(crate) async fn next(&mut self) -> WireEvent {
        poll_fn(|context| self.poll_next(context)).await
    }

    pub(crate) fn poll_next(&mut self, context: &mut Context<'_>) -> Poll<WireEvent> {
        let event = ready!(self.events.poll_recv(context));
        Poll::Ready(event.unwrap_or(WireEvent::Gone))
    }
}

async fn serve(
    connecting: impl Future<Output = Result<Socket, SocketError>>,
    mut wanted: UnboundedReceiver<Order>,
    farewell: Duration,
    pings: Option<Duration>,
    told: &UnboundedSender<WireEvent>,
) {
    let tell = |event| {
        let _ = told.send(event);
    };
    let mut early = VecDeque::new();
    let mut connecting = std::pin::pin!(connecting);
    let socket = loop {
        tokio::select! {
            socket = &mut connecting => break socket,
            order = wanted.recv() => match order {
                Some(Order::Say(frame)) => early.push_back(frame),
                Some(Order::Close(_)) | None => return,
            },
        }
    };
    let Socket {
        mut sender,
        mut listener,
    } = match socket {
        Ok(socket) => socket,
        Err(error) => return tell(WireEvent::Refused(error)),
    };
    tell(WireEvent::Opened);
    let mut pinged = None;
    let mut next_ping = pings.map(|pause| Instant::now() + pause);
    let code = loop {
        let frame = if let Some(frame) = early.pop_front() {
            Some(frame)
        } else {
            tokio::select! {
                biased;
                heard = listener.next() => match heard {
                    Ok(frame) => {
                        tell(WireEvent::Heard(frame));
                        continue;
                    }
                    Err(error) => return tell(WireEvent::Lost { writing: false, error }),
                },
                order = wanted.recv() => match order {
                    Some(Order::Say(frame)) => Some(frame),
                    Some(Order::Close(code)) => break code,
                    None => break NORMAL,
                },
                () = async { sleep_until(next_ping.unwrap()).await }, if next_ping.is_some() => {
                    if pinged.is_some_and(|pinged| listener.last_heard() < pinged) {
                        let error = SocketError::Transport(TransportError::Timeout);
                        return tell(WireEvent::Lost { writing: false, error });
                    }
                    None
                }
            }
        };
        let pings_now = frame.is_none();
        let writing = async {
            match frame {
                Some(Frame::Text(text)) => sender.text(text).await,
                Some(Frame::Binary(bytes)) => sender.binary(bytes).await,
                None => sender.ping().await,
            }
        };
        let written = timeout(WRITING, writing)
            .await
            .unwrap_or(Err(SocketError::Transport(TransportError::Timeout)));
        match written {
            Ok(()) if pings_now => {
                let now = Instant::now();
                pinged = Some(now);
                next_ping = pings.map(|pause| now + pause);
            }
            Ok(()) => tell(WireEvent::Said),
            Err(error) => {
                let farewell = timeout(LAST_WORDS, async {
                    loop {
                        match listener.next().await {
                            Ok(frame) => tell(WireEvent::Heard(frame)),
                            Err(error) => break error,
                        }
                    }
                });
                let error = match farewell.await {
                    Ok(closed @ SocketError::Closed(Closed { code: Some(_), .. })) => closed,
                    _ => error,
                };
                return tell(WireEvent::Lost {
                    writing: true,
                    error,
                });
            }
        }
    };
    let _ = timeout(farewell, async {
        if sender.close(code).await.is_ok() {
            while listener.next().await.is_ok() {}
        }
    })
    .await;
}
