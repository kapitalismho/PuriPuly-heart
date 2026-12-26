mod connection;
pub mod pool;
pub(crate) mod wire;

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use puripuly_base::Failure;
use puripuly_network::{HttpClients, Secret};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::Instant;
use url::Url;

use self::connection::{News, Question, Way};
pub use self::pool::Readiness;
use self::pool::{Effect, Event, MOST_CONNECTIONS, Pool, Slot, Ticket};
use crate::answer::Read;
use crate::failure;
use crate::translator::{Disposition, Reporter};

pub(crate) const RESPONSES: &str = "wss://api.openai.com/v1/responses";

#[derive(Clone, Debug)]
pub struct AccessToken {
    pub secret: Secret,
    pub generation: u64,
}

#[derive(Clone, Debug)]
pub enum NoToken {
    SignInRequired(Failure),
    Unavailable(Failure),
}

pub type Access<'a> = Pin<Box<dyn Future<Output = Result<AccessToken, NoToken>> + Send + 'a>>;

pub trait AccessTokens: Send + Sync {
    fn access(&self) -> Access<'_>;
    fn refused(&self, generation: u64);
    fn generation(&self) -> watch::Receiver<u64>;
}

#[derive(Debug)]
pub(crate) struct Refusal {
    pub(crate) failure: Failure,
    pub(crate) renewable: bool,
}

pub(crate) struct ChatGpt {
    tokens: Arc<dyn AccessTokens>,
    commands: mpsc::UnboundedSender<Command>,
}

pub(crate) struct Asked {
    message: Arc<str>,
    exchanges: Mutex<Vec<Exchange>>,
    pub(crate) twice: bool,
}

struct Exchange {
    answer: oneshot::Receiver<Result<Read, Refusal>>,
    may_renew: bool,
}

enum Command {
    Keep(Readiness),
    Ask(Waiting),
}

enum Input {
    Command(Command),
    News(News),
    Token,
}

struct Waiting {
    message: Arc<str>,
    twice: bool,
    since: Instant,
    granted: oneshot::Sender<Result<Granted, Refusal>>,
}

type Granted = Vec<oneshot::Receiver<Result<Read, Refusal>>>;

struct Owner {
    way: Arc<Way>,
    pool: Pool,
    generation: watch::Receiver<u64>,
    known: u64,
    commands: mpsc::UnboundedReceiver<Command>,
    news: mpsc::UnboundedReceiver<News>,
    tell: mpsc::UnboundedSender<News>,
    connections: BTreeMap<Slot, mpsc::UnboundedSender<Question>>,
    waiting: BTreeMap<Ticket, Waiting>,
    next: u64,
}

impl From<Failure> for Refusal {
    fn from(failure: Failure) -> Self {
        Self {
            failure,
            renewable: false,
        }
    }
}

impl From<NoToken> for Refusal {
    fn from(refused: NoToken) -> Self {
        Self::from(match refused {
            NoToken::SignInRequired(failure) => failure::sign_in_required(failure),
            NoToken::Unavailable(failure) => failure::no_token(&failure),
        })
    }
}

impl ChatGpt {
    pub(crate) fn new(
        url: &str,
        http: HttpClients,
        tokens: Arc<dyn AccessTokens>,
        report: Reporter,
    ) -> Self {
        let (commands, inbox) = mpsc::unbounded_channel();
        let (tell, news) = mpsc::unbounded_channel();
        let mut generation = tokens.generation();
        let known = *generation.borrow_and_update();
        let owner = Owner {
            way: Arc::new(Way {
                url: Url::parse(url).expect("a constant address"),
                http,
                tokens: Arc::clone(&tokens),
                report,
            }),
            pool: Pool::new(MOST_CONNECTIONS, known),
            generation,
            known,
            commands: inbox,
            news,
            tell,
            connections: BTreeMap::new(),
            waiting: BTreeMap::new(),
            next: 0,
        };
        tokio::spawn(owner.run());
        Self { tokens, commands }
    }

    pub(crate) fn keep(&self, readiness: Readiness) {
        let _ = self.commands.send(Command::Keep(readiness));
    }

    pub(crate) async fn ask(&self, message: String) -> Result<Asked, Failure> {
        let message: Arc<str> = message.into();
        let exchanges = self.admit(&message, true, true).await?;
        Ok(Asked {
            message,
            twice: exchanges.len() == 2,
            exchanges: Mutex::new(exchanges),
        })
    }

    pub(crate) async fn answer(&self, asked: &Asked) -> Result<Read, Failure> {
        let ready = asked
            .exchanges
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop();
        let exchange = match ready {
            Some(exchange) => exchange,
            None => self.admit_once(&asked.message, true).await?,
        };
        match exchange.finish().await {
            Err((refusal, true)) if refusal.renewable => {
                let again = self.admit_once(&asked.message, false).await?;
                again.finish().await
            }
            result => result,
        }
        .map_err(|(refusal, _)| refusal.failure)
    }

    async fn admit_once(&self, message: &Arc<str>, may_renew: bool) -> Result<Exchange, Failure> {
        let mut exchanges = self.admit(message, false, may_renew).await?;
        Ok(exchanges.remove(0))
    }

    async fn admit(
        &self,
        message: &Arc<str>,
        twice: bool,
        mut may_renew: bool,
    ) -> Result<Vec<Exchange>, Failure> {
        let since = Instant::now();
        loop {
            self.tokens
                .access()
                .await
                .map_err(|refused| Refusal::from(refused).failure)?;
            let (granted, grant) = oneshot::channel();
            let _ = self.commands.send(Command::Ask(Waiting {
                message: Arc::clone(message),
                twice,
                since,
                granted,
            }));
            let refusal = match grant.await.unwrap_or_else(|_| Err(wire::dropped())) {
                Ok(answers) => {
                    let exchange = |answer| Exchange { answer, may_renew };
                    return Ok(answers.into_iter().map(exchange).collect());
                }
                Err(refusal) => refusal,
            };
            if !refusal.renewable || !may_renew {
                return Err(refusal.failure);
            }
            may_renew = false;
        }
    }
}

impl Exchange {
    async fn finish(self) -> Result<Read, (Refusal, bool)> {
        self.answer
            .await
            .unwrap_or_else(|_| Err(wire::dropped()))
            .map_err(|refusal| (refusal, self.may_renew))
    }
}

impl Owner {
    async fn run(mut self) {
        loop {
            let input = tokio::select! {
                biased;
                Some(news) = self.news.recv() => Input::News(news),
                command = self.commands.recv() => match command {
                    None => return,
                    Some(command) => Input::Command(command),
                },
                Ok(()) = self.generation.changed() => Input::Token,
            };
            let generation = *self.generation.borrow_and_update();
            if std::mem::replace(&mut self.known, generation) != generation {
                self.step(Event::TokenIs(generation), None);
            }
            let left: Vec<Ticket> = self
                .waiting
                .iter()
                .filter(|(_, waiting)| waiting.granted.is_closed())
                .map(|(ticket, _)| *ticket)
                .collect();
            for ticket in left {
                self.waiting.remove(&ticket);
                self.step(Event::Left(ticket), None);
            }
            let (event, refusal) = match input {
                Input::Token => continue,
                Input::Command(Command::Keep(readiness)) => (Event::Keep(readiness), None),
                Input::Command(Command::Ask(waiting)) => {
                    let ticket = Ticket(self.next);
                    self.next += 1;
                    let twice = waiting.twice;
                    self.waiting.insert(ticket, waiting);
                    (Event::Asked { ticket, twice }, None)
                }
                Input::News(news) => self.heard(news),
            };
            self.step(event, refusal);
        }
    }

    fn heard(&mut self, news: News) -> (Event, Option<Refusal>) {
        let event = match news {
            News::Opened { slot, generation } => Event::Opened { slot, generation },
            News::NotOpened { slot, refusal } => {
                self.connections.remove(&slot);
                return (Event::NotOpened(slot), Some(refusal));
            }
            News::Answered(slot) => Event::Answered(slot),
            News::Broken(slot) => Event::Broken(slot),
            News::Silent(slot) => Event::Silent(slot),
            News::Lost { slot, lasted } => Event::Lost { slot, lasted },
            News::Closed(slot) => Event::Closed(slot),
        };
        if let Event::Broken(slot) | Event::Silent(slot) | Event::Lost { slot, .. } = event {
            self.connections.remove(&slot);
        }
        (event, None)
    }

    fn step(&mut self, event: Event, mut refusal: Option<Refusal>) {
        for effect in self.pool.on_event(event) {
            match effect {
                Effect::Open(slot) => {
                    let (line, questions) = mpsc::unbounded_channel();
                    self.connections.insert(slot, line);
                    let (way, tell) = (Arc::clone(&self.way), self.tell.clone());
                    tokio::spawn(connection::run(slot, way, questions, tell));
                }
                Effect::Close(slot) => {
                    self.connections.remove(&slot);
                }
                Effect::Give {
                    ticket,
                    first,
                    second,
                } => {
                    let waiting = self
                        .waiting
                        .remove(&ticket)
                        .expect("only who waits is served");
                    let waited = waiting.since.elapsed();
                    let answers = [Some(first), second]
                        .into_iter()
                        .flatten()
                        .map(|slot| self.put(slot, &waiting.message, waited))
                        .collect();
                    let _ = waiting.granted.send(Ok(answers));
                }
                Effect::Refuse(ticket) => {
                    if let Some(waiting) = self.waiting.remove(&ticket)
                        && let Some(refusal) = refusal.take()
                    {
                        let _ = waiting.granted.send(Err(refusal));
                    }
                }
            }
        }
        if let Some(refusal) = refusal {
            (self.way.report)(refusal.failure, Disposition::Degraded);
        }
    }

    fn put(
        &self,
        slot: Slot,
        message: &Arc<str>,
        waited: Duration,
    ) -> oneshot::Receiver<Result<Read, Refusal>> {
        let (answer, answered) = oneshot::channel();
        if let Some(line) = self.connections.get(&slot) {
            let _ = line.send(Question {
                message: Arc::clone(message),
                waited,
                answer,
            });
        }
        answered
    }
}
