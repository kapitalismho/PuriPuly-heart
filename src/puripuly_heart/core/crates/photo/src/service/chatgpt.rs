use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use puripuly_network::{Frame, HttpClients, Secret, Socket, SocketError};
use reqwest::header::{AUTHORIZATION, HeaderMap};
use serde_json::{Map, Value};
use tokio::sync::mpsc::UnboundedSender;
use url::Url;

use super::responses::{self, Heard};
use super::{News, Question, read, say};
use crate::problem::Problem;
use crate::prompt::Detail;
use crate::wire::Written;

const RESPONSES: &str = "wss://api.openai.com/v1/responses";
const OPENS_WITHIN: Duration = Duration::from_secs(15);

pub struct AccessToken {
    pub secret: Secret,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoToken {
    SignInRequired,
    Unavailable,
}

pub type Token<'a> = Pin<Box<dyn Future<Output = Result<AccessToken, NoToken>> + Send + 'a>>;

pub trait AccessTokens: Send + Sync {
    fn access(&self) -> Token<'_>;
    fn refused(&self, generation: u64);
}

pub(super) struct Line {
    socket: Socket,
    tokens: Arc<dyn AccessTokens>,
    generation: u64,
}

fn lost(error: SocketError) -> Problem {
    match error {
        SocketError::Refused { status, .. } => Problem::of_status(status),
        SocketError::Transport(error) => error.into(),
        SocketError::Closed(_) => Problem::TRANSPORT,
    }
}

pub(crate) fn message(question: &Question, detail: Detail) -> String {
    let mut message = Map::from_iter([("type".to_owned(), "response.create".into())]);
    message.extend(responses::asked(question, detail));
    let message = Written::SpacedAscii.write(&message.into());
    String::from_utf8(message).expect("JSON is UTF-8")
}

impl Line {
    pub(super) async fn open(
        http: &HttpClients,
        tokens: Arc<dyn AccessTokens>,
    ) -> Result<Self, Problem> {
        let token = tokens.access().await.map_err(|missing| match missing {
            NoToken::SignInRequired => Problem::REFUSED_KEY,
            NoToken::Unavailable => Problem::TRANSPORT,
        })?;
        let bearer = responses::bearer(token.secret.expose())?;
        let headers = HeaderMap::from_iter([(AUTHORIZATION, bearer)]);
        let url = Url::parse(RESPONSES).expect("a constant address");
        let connecting = Socket::connect(http.sockets()?, &url, headers, OPENS_WITHIN);
        let socket = connecting.await.map_err(lost).inspect_err(|problem| {
            if *problem == Problem::REFUSED_KEY {
                tokens.refused(token.generation);
            }
        })?;
        Ok(Self {
            socket,
            tokens,
            generation: token.generation,
        })
    }

    pub(super) async fn ask(
        &mut self,
        question: &Question,
        detail: Detail,
        told: &UnboundedSender<News>,
    ) -> Result<(), Problem> {
        let message = message(question, detail);
        let _ = told.send(News::Sent(None));
        self.socket.sender.text(message).await.map_err(lost)?;
        let mut heard = Heard::default();
        loop {
            let event = match self.socket.listener.next().await.map_err(lost)? {
                Frame::Text(text) => read(&text)?,
                Frame::Binary(bytes) => serde_json::from_slice::<Map<String, Value>>(&bytes)
                    .map_err(|_| Problem::INVALID)?,
            };
            let answered = heard.hear(&event, false, |text| say(told, text));
            let finished = answered.inspect_err(|problem| {
                if *problem == Problem::REFUSED_KEY {
                    self.tokens.refused(self.generation);
                }
            })?;
            if let Some(finished) = finished {
                let _ = told.send(finished);
                return Ok(());
            }
        }
    }
}
