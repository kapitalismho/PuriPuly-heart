pub(crate) mod chatgpt;
pub(crate) mod custom;
pub(crate) mod google;
pub(crate) mod relay;
pub(crate) mod responses;
mod selected;

use std::sync::Arc;
use std::time::{Duration, Instant};

use puripuly_network::{HttpClients, Secret};
use serde_json::Value;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;
use tokio::task::AbortHandle;

use crate::coordinates::Coordinates;
use crate::picture::Picture;
use crate::problem::Problem;
use crate::prompt::Detail;
use crate::way;
use custom::Server;

pub use chatgpt::{AccessToken, AccessTokens, NoToken, Token};
pub use google::Tuning;

const ANSWERS_WITHIN: Duration = Duration::from_secs(240);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Luna,
    Helium,
    FlashLite,
    Custom,
}

#[derive(Clone)]
pub enum Service {
    Managed(relay::Line),
    ChatGpt(Arc<dyn AccessTokens>),
    OpenAi(Secret),
    Google(Secret, Model),
    Custom(Arc<Server>, Option<Coordinates>),
}

#[derive(Clone, Debug)]
pub struct Question {
    pub picture: Arc<Picture>,
    pub language: Arc<str>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum News {
    Opened { took_ms: f64 },
    Learned(Coordinates),
    Sent(Option<Coordinates>),
    Text(String),
    Finished { model: String, usage: Value },
    Failed(Problem),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Manner {
    pub detail: Detail,
    pub tuning: Tuning,
}

pub struct Exchange {
    question: Option<oneshot::Sender<Question>>,
    news: UnboundedReceiver<News>,
    task: AbortHandle,
}

impl Model {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Luna => "gpt-6-luna",
            Self::Helium => "gemini-helium",
            Self::FlashLite => "gemini-3.5-flash-lite",
            Self::Custom => "custom",
        }
    }

    pub fn is_google(self) -> bool {
        matches!(self, Self::Helium | Self::FlashLite)
    }
}

impl Service {
    pub fn own_server(settings: &puripuly_settings::Photo, key: &str) -> Option<Self> {
        let server = way::server(settings, key)?;
        Some(Self::Custom(Arc::new(server), way::stated(settings)))
    }
}

impl Exchange {
    pub fn open(service: Service, http: HttpClients, manner: Manner) -> Self {
        let (question, asked) = oneshot::channel();
        let (told, news) = mpsc::unbounded_channel();
        let task = tokio::spawn(async move {
            if let Err(problem) = exchange(service, &http, manner, asked, &told).await {
                log::warn!(
                    "photo_provider_failure code={} retryable={} quota={}",
                    problem.code,
                    problem.again,
                    problem.quota
                );
                let _ = told.send(News::Failed(problem));
            }
        });
        Self {
            question: Some(question),
            news,
            task: task.abort_handle(),
        }
    }

    pub fn ask(&mut self, question: Question) {
        if let Some(asking) = self.question.take() {
            let _ = asking.send(question);
        }
    }

    pub async fn next(&mut self) -> Option<News> {
        self.news.recv().await
    }
}

impl Drop for Exchange {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn exchange(
    service: Service,
    http: &HttpClients,
    manner: Manner,
    asked: oneshot::Receiver<Question>,
    told: &UnboundedSender<News>,
) -> Result<(), Problem> {
    let began = Instant::now();
    let opened = || {
        let took_ms = began.elapsed().as_secs_f64() * 1000.0;
        let _ = told.send(News::Opened { took_ms });
    };
    match service {
        Service::Google(key, model) => {
            google::look_up(http, &key, model).await?;
            opened();
            let Ok(question) = asked.await else {
                return Ok(());
            };
            within(google::ask(http, &key, model, &question, manner, told)).await
        }
        Service::OpenAi(key) => {
            opened();
            let Ok(question) = asked.await else {
                return Ok(());
            };
            responses::ask(http, &key, &question, manner.detail, told).await
        }
        Service::Managed(line) => {
            let token = line.token().await?;
            opened();
            let Ok(question) = asked.await else {
                return Ok(());
            };
            line.ask(http, token, &question, told).await
        }
        Service::ChatGpt(tokens) => {
            let mut line = chatgpt::Line::open(http, tokens).await?;
            opened();
            let Ok(question) = asked.await else {
                return Ok(());
            };
            within(line.ask(&question, manner.detail, told)).await
        }
        Service::Custom(server, known) => {
            opened();
            let Ok(question) = asked.await else {
                return Ok(());
            };
            let coordinates = match known {
                Some(coordinates) => coordinates,
                None => {
                    let coordinates = custom::measure(&server, http).await?;
                    let _ = told.send(News::Learned(coordinates));
                    coordinates
                }
            };
            custom::ask(&server, http, coordinates, &question, manner.detail, told).await
        }
    }
}

async fn within(asking: impl Future<Output = Result<(), Problem>>) -> Result<(), Problem> {
    let answered = tokio::time::timeout(ANSWERS_WITHIN, asking).await;
    answered.unwrap_or(Err(Problem::TIMEOUT))
}

pub(crate) fn read(text: &str) -> Result<serde_json::Map<String, Value>, Problem> {
    serde_json::from_str(text).map_err(|_| Problem::INVALID)
}

pub(crate) fn told(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(fields)) => !fields.is_empty(),
        Some(Value::Number(number)) => number.as_f64() != Some(0.0),
        Some(Value::Bool(true)) => true,
    }
}

fn say(told: &UnboundedSender<News>, text: String) {
    if !text.is_empty() {
        let _ = told.send(News::Text(text));
    }
}
