use std::sync::Arc;
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use tokio::sync::{mpsc, oneshot};
use tokio::time::{Instant, sleep_until, timeout, timeout_at};
use url::Url;

use super::pool::Slot;
use super::wire::{self, Heard};
use super::{AccessTokens, Refusal};
use crate::answer::Read;
use crate::failure;
use crate::service::Provider;
use crate::translator::{Disposition, Reporter};
use puripuly_network::{Frame, HttpClients, Socket, SocketError, TransportError};

const OPENS_WITHIN: Duration = Duration::from_secs(15);
const ANSWERS_WITHIN: Duration = Duration::from_secs(30);
const CLOSES_WITHIN: Duration = Duration::from_secs(2);
const SIGN_OF_LIFE: Duration = Duration::from_secs(20);
const ECHOES_WITHIN: Duration = Duration::from_secs(10);
const OVERSLEPT: Duration = Duration::from_secs(10);

pub(super) struct Way {
    pub(super) url: Url,
    pub(super) http: HttpClients,
    pub(super) tokens: Arc<dyn AccessTokens>,
    pub(super) report: Reporter,
}

pub(super) struct Question {
    pub(super) message: Arc<str>,
    pub(super) waited: Duration,
    pub(super) answer: oneshot::Sender<Result<Read, Refusal>>,
}

pub(super) enum News {
    Opened { slot: Slot, generation: u64 },
    NotOpened { slot: Slot, refusal: Refusal },
    Answered(Slot),
    Broken(Slot),
    Silent(Slot),
    Lost { slot: Slot, lasted: bool },
    Closed(Slot),
}

struct Connection {
    way: Arc<Way>,
    socket: Socket,
    generation: u64,
    used: bool,
    due: Instant,
}

pub(super) async fn run(
    slot: Slot,
    way: Arc<Way>,
    mut questions: mpsc::UnboundedReceiver<Question>,
    news: mpsc::UnboundedSender<News>,
) {
    let tell = |event| {
        let _ = news.send(event);
    };
    let opened = tokio::select! {
        opened = Connection::open(way) => opened,
        _ = questions.recv() => return,
    };
    let mut connection = match opened {
        Ok(connection) => connection,
        Err(refusal) => return tell(News::NotOpened { slot, refusal }),
    };
    let generation = connection.generation;
    tell(News::Opened { slot, generation });
    let opened = Instant::now();
    loop {
        let question = tokio::select! {
            biased;
            question = questions.recv() => question,
            () = connection.lost() => {
                let lasted = opened.elapsed() >= SIGN_OF_LIFE;
                return tell(News::Lost { slot, lasted });
            }
        };
        let Some(question) = question else { break };
        let asked = Instant::now();
        let result = connection.answer(&question).await;
        let goes_on = result.is_ok();
        let silent = !goes_on && connection.socket.listener.last_heard() < asked;
        tell(match () {
            () if goes_on => News::Answered(slot),
            () if silent => News::Silent(slot),
            () => News::Broken(slot),
        });
        if let Err(Err(refusal)) = question.answer.send(result) {
            (connection.way.report)(refusal.failure, Disposition::Degraded);
        }
        if silent {
            return;
        }
        if !goes_on {
            break;
        }
    }
    let _ = timeout(CLOSES_WITHIN, connection.socket.sender.close(1000)).await;
    tell(News::Closed(slot));
}

impl Connection {
    async fn open(way: Arc<Way>) -> Result<Self, Refusal> {
        let opening = async {
            let token = way.tokens.access().await?;
            let transport =
                |error| Refusal::from(failure::transport(Provider::ChatGpt, "translate", &error));
            let mut bearer = HeaderValue::from_str(&format!("Bearer {}", token.secret.expose()))
                .map_err(|_| transport(TransportError::Misconfigured("invalid_credential")))?;
            bearer.set_sensitive(true);
            let headers = HeaderMap::from_iter([(AUTHORIZATION, bearer)]);
            let client = way.http.sockets().map_err(transport)?;
            let socket = Socket::connect(client, &way.url, headers, OPENS_WITHIN)
                .await
                .map_err(|error| match error {
                    SocketError::Refused { status, .. } => {
                        if status == 401 {
                            way.tokens.refused(token.generation);
                        }
                        wire::refused(Some(status), None)
                    }
                    SocketError::Transport(error) => transport(error),
                    SocketError::Closed(_) => wire::dropped(),
                })?;
            Ok::<_, Refusal>((socket, token.generation))
        };
        let (socket, generation) = timeout(OPENS_WITHIN, opening).await.unwrap_or_else(|_| {
            let error = TransportError::Timeout;
            Err(failure::transport(Provider::ChatGpt, "translate", &error).into())
        })?;
        Ok(Self {
            way,
            socket,
            generation,
            used: false,
            due: Instant::now() + SIGN_OF_LIFE,
        })
    }

    async fn lost(&mut self) {
        let mut asked: Option<Instant> = None;
        loop {
            self.due = asked.unwrap_or_else(Instant::now) + SIGN_OF_LIFE;
            tokio::select! {
                frame = self.socket.listener.next() => if frame.is_err() {
                    return;
                },
                () = sleep_until(self.due) => {
                    let silent = asked.is_some_and(|asked| self.socket.listener.last_heard() < asked);
                    if silent || self.overslept() || self.socket.sender.ping().await.is_err() {
                        return;
                    }
                    asked = Some(Instant::now());
                }
            }
        }
    }

    fn overslept(&self) -> bool {
        Instant::now() > self.due + OVERSLEPT
    }

    async fn answer(&mut self, question: &Question) -> Result<Read, Refusal> {
        if self.overslept() {
            return Err(wire::silent());
        }
        let reused = std::mem::replace(&mut self.used, true);
        let sent = Instant::now();
        let mut first = None;
        let exchange = self.exchange(&question.message, sent, &mut first);
        let result = timeout(ANSWERS_WITHIN, exchange).await.unwrap_or_else(|_| {
            let error = TransportError::Timeout;
            Err(failure::transport(Provider::ChatGpt, "translate", &error).into())
        });
        let result = result.map(|mut read| {
            let first = first.map_or(0, |first: Duration| first.as_millis());
            read.usage = format!(
                " transport=websocket network_ms={} ttft_ms={first} connection_wait_ms={} connection_reused={reused}{}",
                sent.elapsed().as_millis(),
                question.waited.as_millis(),
                read.usage,
            );
            read
        });
        if let Err(refusal) = &result
            && refusal.failure.status == Some(401)
        {
            self.way.tokens.refused(self.generation);
        }
        self.due = Instant::now() + SIGN_OF_LIFE;
        result
    }

    async fn exchange(
        &mut self,
        message: &str,
        sent: Instant,
        first: &mut Option<Duration>,
    ) -> Result<Read, Refusal> {
        let broken = |_| wire::dropped();
        let sending = self.socket.sender.text(message.to_owned());
        sending.await.map_err(broken)?;
        self.socket.sender.ping().await.map_err(broken)?;
        let mut alive = false;
        let mut heard = Heard::default();
        loop {
            let next = self.socket.listener.next();
            let frame = if alive {
                next.await
            } else {
                match timeout_at(sent + ECHOES_WITHIN, next).await {
                    Ok(frame) => frame,
                    Err(_) if self.socket.listener.last_heard() < sent => {
                        return Err(wire::silent());
                    }
                    Err(_) => {
                        alive = true;
                        continue;
                    }
                }
            };
            alive = true;
            let read = match frame.map_err(broken)? {
                Frame::Text(text) => heard.hear(text.as_bytes()),
                Frame::Binary(bytes) => heard.hear(&bytes),
            }?;
            if first.is_none() && !heard.is_empty() {
                *first = Some(sent.elapsed());
            }
            if let Some(read) = read {
                return Ok(read);
            }
        }
    }
}
