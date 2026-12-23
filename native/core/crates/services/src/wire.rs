use std::collections::VecDeque;
use std::future::poll_fn;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use puripuly_network::{Closed, Frame, Socket, SocketError, TransportError};
use reqwest::Client;
use reqwest::header::HeaderMap;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::time::timeout;
use url::Url;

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

pub(crate) struct Wire {
    orders: UnboundedSender<Order>,
    events: UnboundedReceiver<WireEvent>,
}

impl Wire {
    pub(crate) fn open(
        client: &Client,
        url: Url,
        headers: HeaderMap,
        within: Duration,
        farewell: Duration,
    ) -> Self {
        let (orders, wanted) = unbounded_channel();
        let (told, events) = unbounded_channel();
        let client = client.clone();
        tokio::spawn(async move {
            let connecting = Socket::connect(&client, &url, headers, within);
            serve(connecting, wanted, farewell, &told).await;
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
    let code = loop {
        let frame = if let Some(frame) = early.pop_front() {
            frame
        } else {
            tokio::select! {
                order = wanted.recv() => match order {
                    Some(Order::Say(frame)) => frame,
                    Some(Order::Close(code)) => break code,
                    None => break NORMAL,
                },
                heard = listener.next() => match heard {
                    Ok(frame) => {
                        tell(WireEvent::Heard(frame));
                        continue;
                    }
                    Err(error) => return tell(WireEvent::Lost { writing: false, error }),
                },
            }
        };
        let writing = async {
            match frame {
                Frame::Text(text) => sender.text(text).await,
                Frame::Binary(bytes) => sender.binary(bytes).await,
            }
        };
        let written = timeout(WRITING, writing)
            .await
            .unwrap_or(Err(SocketError::Transport(TransportError::Timeout)));
        match written {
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
