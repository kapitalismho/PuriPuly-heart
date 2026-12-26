use std::collections::BTreeMap;
use std::future::poll_fn;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use puripuly_base::speech::{Outcome, Recognizer, SourceLanguage};
use puripuly_base::{Channel, Clock, FailureCategory};
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition::{News, Order, Refusal, Service, Session, Terms};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::time::sleep_until;
use url::Url;
use uuid::Uuid;

use crate::failure;
use crate::language;
use crate::wire::{Line, Wire, WireEvent};
use machine::{Effect, Event, LineId, Machine, Wishes};

mod machine;
#[cfg(test)]
mod tests;

const PROVIDER: &str = "qwen_audio";
const MOST_HINTS: usize = 4;
const CONNECTING: Duration = Duration::from_secs(5);
const FAREWELL: Duration = Duration::from_secs(5);
const NORMAL: u16 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QwenHost<'a> {
    Beijing,
    Singapore,
    Workspace(&'a str),
}

pub struct Qwen {
    http: HttpClients,
    endpoint: String,
    key: Secret,
    hotwords: Vec<String>,
}

impl Qwen {
    pub fn new(http: HttpClients, host: QwenHost, key: Secret, hotwords: Vec<String>) -> Self {
        let host = match host {
            QwenHost::Beijing => "dashscope.aliyuncs.com",
            QwenHost::Singapore => "dashscope-intl.aliyuncs.com",
            QwenHost::Workspace(host) => host,
        };
        Self::at(
            http,
            format!("wss://{host}/api-ws/v1/inference"),
            key,
            hotwords,
        )
    }

    pub(crate) fn at(
        http: HttpClients,
        endpoint: String,
        key: Secret,
        hotwords: Vec<String>,
    ) -> Self {
        Self {
            http,
            endpoint,
            key,
            hotwords,
        }
    }

    fn wishes(&self, channel: Channel, words: &[String], source: &SourceLanguage) -> Wishes {
        Wishes {
            channel,
            hints: language::hints(source, MOST_HINTS, language::qwen_audio),
            hotwords: words.to_vec(),
        }
    }

    fn listen(
        &self,
        channel: Channel,
        words: &[String],
        recognizer: &Recognizer,
        clock: Clock,
    ) -> Session {
        let wishes = self.wishes(channel, words, &recognizer.source);
        let machine = Machine::new(wishes, &Uuid::new_v4().simple().to_string());
        let line = self.line();
        Session::start(async move |orders, news| match line {
            Ok((line, url)) => run(machine, &line, &url, orders, &news, clock).await,
            Err(refusal) => {
                let _ = news.send(News::Lost(refusal));
            }
        })
    }

    fn line(&self) -> Result<(Line, Url), Refusal> {
        let refusal = |failure| Refusal {
            failure,
            again: false,
            rest: None,
        };
        let client = self.http.sockets().map_err(|error| {
            refusal(failure::transport(
                PROVIDER,
                "readiness",
                "provider_not_ready",
                error,
            ))
        })?;
        let unusable = |what: &str| {
            let failure = failure::failure(
                PROVIDER,
                "readiness",
                "provider_not_ready",
                FailureCategory::Configuration,
            );
            refusal(failure.with("reason", what))
        };
        let url = Url::parse(&self.endpoint).map_err(|_| unusable("invalid_url"))?;
        let mut bearer = HeaderValue::from_str(&format!("Bearer {}", self.key.expose()))
            .map_err(|_| unusable("invalid_credential"))?;
        bearer.set_sensitive(true);
        let line = Line {
            client: client.clone(),
            headers: HeaderMap::from_iter([(AUTHORIZATION, bearer)]),
            within: CONNECTING,
            farewell: FAREWELL,
            pings: None,
        };
        Ok((line, url))
    }
}

impl Service for Qwen {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn terms(&self, _channel: Channel) -> Terms {
        Terms {
            overlapping: true,
            ..Terms::default()
        }
    }

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, clock: Clock) -> Session {
        self.listen(channel, &self.hotwords, &recognizer, clock)
    }

    fn open_command(
        &self,
        channel: Channel,
        recognizer: Arc<Recognizer>,
        clock: Clock,
        words: Arc<[String]>,
    ) -> Session {
        self.listen(channel, &words, &recognizer, clock)
    }
}

async fn run(
    mut machine: Machine,
    line: &Line,
    url: &Url,
    mut orders: UnboundedReceiver<Order>,
    news: &UnboundedSender<News>,
    clock: Clock,
) {
    let mut wires: BTreeMap<LineId, Wire> = BTreeMap::new();
    let mut effects = vec![machine.begin()];
    let mut listening = true;
    loop {
        for effect in effects.drain(..) {
            match effect {
                Effect::Connect(id) => {
                    wires.insert(id, Wire::open(line, url.clone()));
                }
                Effect::Say(line, frame) => {
                    if let Some(wire) = wires.get(&line) {
                        wire.say(frame);
                    }
                }
                Effect::Close(line) => {
                    if let Some(wire) = wires.get(&line) {
                        wire.close(NORMAL);
                    }
                }
                Effect::News(message) => {
                    note(machine.channel(), &message);
                    let _ = news.send(message);
                }
                Effect::End => return,
            }
        }
        let wake = machine.next_wake().map(|at| clock.instant(at).into());
        let event = tokio::select! {
            (line, event) = next(&mut wires) => {
                if event == WireEvent::Gone {
                    wires.remove(&line);
                }
                Event::Wire(line, event)
            }
            order = orders.recv(), if listening => {
                let order = order.unwrap_or(Order::Close);
                listening = order != Order::Close;
                Event::Order(order)
            }
            () = async { sleep_until(wake.unwrap()).await }, if wake.is_some() => Event::Tick,
        };
        effects = machine.on_event(clock.now(), event);
    }
}

async fn next(wires: &mut BTreeMap<LineId, Wire>) -> (LineId, WireEvent) {
    poll_fn(|context| {
        for (line, wire) in wires.iter_mut() {
            if let Poll::Ready(event) = wire.poll_next(context) {
                return Poll::Ready((*line, event));
            }
        }
        Poll::Pending
    })
    .await
}

fn note(channel: Channel, news: &News) {
    let News::Closed {
        outcome: Outcome::Failed(failure) | Outcome::Partial(_, failure),
        ..
    } = news
    else {
        return;
    };
    let channel = match channel {
        Channel::Own => "self",
        Channel::Peer => "peer",
    };
    log::warn!(
        "[QwenAudio] task_failed channel={channel} reason={} code={}",
        failure.fields["recognition_cause"]
            .as_str()
            .unwrap_or_default(),
        failure.code,
    );
}
