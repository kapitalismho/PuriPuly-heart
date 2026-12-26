use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use puripuly_base::speech::{Block, Boundary, Position, Recognizer, SourceLanguage};
use puripuly_base::{Channel, Clock, Time};
use puripuly_network::{SocketError, TransportError};
use puripuly_recognition::{News, Order, Service, Session};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{Instant, timeout};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::{WebSocketStream, accept_hdr_async};
use url::Url;

use crate::samples::segment;
use crate::wire::{Line, Wire, WireEvent};

pub(crate) const COMMAND_WORD: &str = "preset";
const PATIENCE: Duration = Duration::from_secs(10);

pub(crate) struct StandIn {
    listener: TcpListener,
    pub(crate) port: u16,
}

pub(crate) struct Caller {
    socket: WebSocketStream<TcpStream>,
    pub(crate) asked: Request,
}

impl StandIn {
    pub(crate) async fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        Self { listener, port }
    }

    pub(crate) async fn called(&self) -> TcpStream {
        let called = timeout(PATIENCE, self.listener.accept()).await;
        called.expect("nobody called").unwrap().0
    }

    pub(crate) async fn nobody_calls(&self) {
        let called = timeout(Duration::from_millis(150), self.listener.accept()).await;
        assert!(called.is_err(), "somebody called");
    }

    pub(crate) async fn answer(&self) -> Caller {
        let mut asked = Request::default();
        let keep = |request: &Request, response: Response| {
            asked = request.clone();
            Ok(response)
        };
        let socket = accept_hdr_async(self.called().await, keep).await.unwrap();
        Caller { socket, asked }
    }

    pub(crate) async fn reply(&self, status: &str, body: &str) -> String {
        self.reply_to_all(status, body).await.0
    }

    pub(crate) async fn reply_to_all(&self, status: &str, body: &str) -> (String, Vec<u8>) {
        let mut stream = self.called().await;
        let mut asked = Vec::new();
        while !asked.ends_with(b"\r\n\r\n") {
            asked.push(stream.read_u8().await.unwrap());
        }
        let asked = String::from_utf8(asked).unwrap();
        let length = asked
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
            .map_or(0, |(_, length)| length.trim().parse().unwrap());
        let mut sent = vec![0; length];
        stream.read_exact(&mut sent).await.unwrap();
        let length = body.len();
        let reply = format!(
            "HTTP/1.1 {status}\r\ncontent-length: {length}\r\nconnection: close\r\n\r\n{body}"
        );
        stream.write_all(reply.as_bytes()).await.unwrap();
        (asked, sent)
    }
}

impl Caller {
    pub(crate) async fn heard(&mut self) -> Message {
        loop {
            let message = timeout(PATIENCE, self.socket.next()).await;
            match message.expect("the caller is silent") {
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                Some(Ok(message)) => return message,
                other => return Message::Text(format!("gone: {other:?}").into()),
            }
        }
    }

    pub(crate) async fn read(&mut self) -> Value {
        match self.heard().await {
            Message::Text(text) => serde_json::from_str(&text).unwrap(),
            other => panic!("{other:?} is not text"),
        }
    }

    pub(crate) async fn tell(&mut self, message: Value) {
        let message = Message::Text(message.to_string().into());
        self.socket.send(message).await.unwrap();
    }

    pub(crate) async fn hang_up(&mut self, code: u16) {
        let frame = CloseFrame {
            code: code.into(),
            reason: "".into(),
        };
        self.socket.close(Some(frame)).await.unwrap();
    }

    pub(crate) async fn is_left(&mut self) {
        let Message::Close(Some(frame)) = self.heard().await else {
            panic!("the caller did not say goodbye");
        };
        assert_eq!(u16::from(frame.code), 1000);
        let _ = timeout(PATIENCE, self.socket.next()).await;
    }

    pub(crate) fn cut(self) {
        self.socket.get_ref().set_zero_linger().unwrap();
    }
}

pub(crate) async fn notices_silence(line: &Line) -> Option<Duration> {
    let server = StandIn::new().await;
    let url = format!("ws://127.0.0.1:{}", server.port);
    let since = Instant::now();
    let mut wire = Wire::open(line, Url::parse(&url).unwrap());
    let caller = server.answer().await;
    assert_eq!(wire.next().await, WireEvent::Opened);
    tokio::time::pause();
    let noticed = timeout(Duration::from_secs(120), wire.next()).await;
    let after = since.elapsed();
    tokio::time::resume();
    drop(caller);
    let lost = WireEvent::Lost {
        writing: false,
        error: SocketError::Transport(TransportError::Timeout),
    };
    noticed.ok().map(|event| {
        assert_eq!(event, lost);
        after
    })
}

pub(crate) struct Talk {
    session: Session,
}

fn recognizer(service: &(impl Service + ?Sized)) -> Arc<Recognizer> {
    Arc::new(Recognizer {
        provider: service.provider().into(),
        revision: 1,
        source: SourceLanguage::Fixed("en".into()),
    })
}

impl Talk {
    pub(crate) fn open(service: &(impl Service + ?Sized), channel: Channel) -> Self {
        let session = service.open(channel, recognizer(service), Clock::default());
        Self { session }
    }

    pub(crate) fn open_command(service: &(impl Service + ?Sized)) -> Self {
        let clock = Clock::default();
        let words = [COMMAND_WORD.to_owned()].into();
        let session = service.open_command(Channel::Own, recognizer(service), clock, words);
        Self { session }
    }

    pub(crate) fn order(&self, order: Order) {
        let _ = self.session.orders.send(order);
    }

    pub(crate) fn begin(&self, number: u64) {
        self.order(Order::Begin {
            segment: segment(number),
            from: Position(0),
            ends_after_ms: 400,
        });
    }

    pub(crate) fn sound(&self, number: u64) {
        self.order(Order::Sound {
            segment: Some(segment(number)),
            block: Block {
                at: Position(0),
                heard: Time::ZERO,
                samples: [0.25; 512].into(),
                likeness: 1.0,
                voiced: true,
            },
        });
    }

    pub(crate) fn end(&self, number: u64) {
        self.order(Order::End {
            segment: segment(number),
            boundary: Boundary::Silence,
            silence_ms: 0,
            length_ms: 32,
            expires: Time(u64::MAX),
        });
    }

    pub(crate) async fn news(&mut self) -> News {
        let news = timeout(PATIENCE, self.session.news.recv()).await;
        news.expect("nothing was told")
            .expect("the session is over")
    }

    pub(crate) async fn is_ready(&mut self) {
        let news = self.news().await;
        assert!(matches!(news, News::Ready(_)), "{news:?}");
    }

    pub(crate) async fn is_quiet(&mut self) {
        let news = timeout(Duration::from_millis(150), self.session.news.recv()).await;
        assert!(news.is_err(), "{news:?}");
    }
}
