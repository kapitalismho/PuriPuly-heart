use std::io;
use std::time::Duration;

use puripuly_base::speech::{Outcome, Position, Transcript};
use puripuly_base::{Clock, Failure, FailureCategory};
use puripuly_recognition::{Manners, News, Order, Refusal, Speech};
use reqwest::header::HeaderMap;
use reqwest::multipart::{Form, Part};
use reqwest::{Client, StatusCode};
use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};
use serde_json::{Map, Value};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use url::Url;

use super::sound::wav;
use super::{PROVIDER, heard_text};
use crate::failure;
use crate::pcm::pcm16;

pub(super) const ANSWERING: Duration = Duration::from_secs(50);
const EXCERPT: usize = 240;

pub(super) struct Offline {
    pub client: Client,
    pub url: Url,
    pub headers: HeaderMap,
    pub fields: Vec<(String, String)>,
    pub within: Duration,
}

struct Refused {
    failure: Failure,
    lost: Option<bool>,
}

struct Spaced;

impl Formatter for Spaced {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        writer.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        writer.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

pub(super) fn manners() -> Manners {
    Manners {
        longest_session: None,
        final_within: ANSWERING + Duration::from_secs(5),
        ..Manners::default()
    }
}

pub(super) fn fields(
    model: &str,
    language: Option<String>,
    extra: &Map<String, Value>,
) -> Vec<(String, String)> {
    let known = [
        ("model", (!model.is_empty()).then(|| model.to_owned())),
        ("language", language),
    ];
    let known = known
        .into_iter()
        .filter(|(name, _)| !extra.contains_key(*name))
        .filter_map(|(name, value)| Some((name.to_owned(), value?)));
    let added = extra.iter().map(|(name, value)| {
        let value = match value {
            Value::String(text) => text.clone(),
            value => spaced(value),
        };
        (name.clone(), value)
    });
    known.chain(added).collect()
}

fn spaced(value: &Value) -> String {
    let mut text = Vec::new();
    value
        .serialize(&mut Serializer::with_formatter(&mut text, Spaced))
        .expect("a JSON value written to memory");
    String::from_utf8(text).expect("JSON is UTF-8")
}

impl Offline {
    pub(super) async fn run(
        self,
        mut orders: UnboundedReceiver<Order>,
        news: UnboundedSender<News>,
        clock: Clock,
    ) {
        let tell = |message| {
            let _ = news.send(message);
        };
        let closed = |segment, outcome| News::Closed {
            speech: Speech::Segment(segment),
            outcome,
            joined: Vec::new(),
        };
        tell(News::Ready(manners()));
        let mut sound = Vec::new();
        let mut up_to = Position::default();
        let mut finishing = false;
        while !finishing && let Some(order) = orders.recv().await {
            let (segment, expires) = match order {
                Order::Begin { .. } => {
                    sound.clear();
                    continue;
                }
                Order::Sound {
                    segment: Some(_),
                    block,
                } => {
                    up_to = Position(block.at.0 + block.samples.len() as u64);
                    sound.extend(pcm16(&block.samples));
                    continue;
                }
                Order::End {
                    segment, expires, ..
                } => (segment, expires),
                Order::Finish | Order::Close => return,
                Order::Sound { segment: None, .. }
                | Order::Wanted { .. }
                | Order::Join { .. }
                | Order::Interrupted(_) => continue,
            };
            if clock.now() >= expires {
                tell(closed(segment, Outcome::Expired));
                continue;
            }
            let accepted = || {
                tell(News::Sent {
                    segment: Some(segment),
                    up_to,
                });
            };
            let asking = tokio::time::timeout(self.within, self.ask(&sound, accepted));
            let answer = tokio::select! {
                answer = asking => answer.unwrap_or_else(|_| Err(late())),
                () = stopped(&mut orders, &mut finishing) => return,
            };
            match answer {
                Ok(text) => tell(closed(segment, outcome(&text))),
                Err(refused) => {
                    tell(closed(segment, Outcome::Failed(refused.failure.clone())));
                    if let Some(again) = refused.lost {
                        return tell(News::Lost(Refusal {
                            failure: refused.failure,
                            again,
                            rest: None,
                        }));
                    }
                }
            }
        }
    }

    async fn ask(&self, sound: &[u8], accepted: impl FnOnce()) -> Result<String, Refused> {
        let file = Part::bytes(wav(sound))
            .file_name("speech.wav")
            .mime_str("audio/wav")
            .expect("a constant type");
        let form = self
            .fields
            .iter()
            .fold(Form::new().percent_encode_noop(), |form, (name, value)| {
                form.text(name.clone(), value.clone())
            })
            .part("file", file);
        let unreachable = |_| Refused {
            failure: failure::failure(
                PROVIDER,
                "receive",
                "unreachable",
                FailureCategory::Connectivity,
            ),
            lost: Some(true),
        };
        let response = self
            .client
            .post(self.url.clone())
            .headers(self.headers.clone())
            .multipart(form)
            .send()
            .await
            .map_err(unreachable)?;
        let status = response.status();
        if status < StatusCode::BAD_REQUEST {
            accepted();
        }
        let body = response.bytes().await.map_err(unreachable)?;
        if status >= StatusCode::BAD_REQUEST {
            let excerpt: String = String::from_utf8_lossy(&body)
                .chars()
                .take(EXCERPT)
                .collect();
            return Err(refusal(status.as_u16(), &excerpt));
        }
        serde_json::from_slice::<Value>(&body)
            .ok()
            .and_then(|answer| heard_text(&answer).map(|text| text.trim().to_owned()))
            .ok_or_else(|| Refused {
                failure: failure::failure(
                    PROVIDER,
                    "receive",
                    "compatibility_mismatch",
                    FailureCategory::Provider,
                ),
                lost: Some(false),
            })
    }
}

fn outcome(text: &str) -> Outcome {
    if text.is_empty() {
        return Outcome::Empty;
    }
    Outcome::Final(Transcript {
        text: text.into(),
        ..Transcript::default()
    })
}

fn late() -> Refused {
    Refused {
        failure: failure::failure(
            PROVIDER,
            "receive",
            "offline_total_timeout",
            FailureCategory::Timeout,
        ),
        lost: Some(true),
    }
}

fn refusal(status: u16, excerpt: &str) -> Refused {
    let excerpt = excerpt.to_lowercase();
    let names_model = excerpt.contains("model");
    let (cause, lost) = match status {
        401 | 403 => ("auth_failure", Some(false)),
        400 | 404 if names_model => ("model_unavailable", Some(false)),
        _ if excerpt.contains("unknown model") || excerpt.contains("model_not_found") => {
            ("model_unavailable", Some(false))
        }
        404 => ("compatibility_mismatch", Some(false)),
        500.. => ("unreachable", Some(true)),
        _ => ("unclassified", None),
    };
    Refused {
        failure: failure::refused(PROVIDER, "receive", cause, status),
        lost,
    }
}

async fn stopped(orders: &mut UnboundedReceiver<Order>, finishing: &mut bool) {
    loop {
        match orders.recv().await {
            Some(Order::Close) | None => return,
            Some(Order::Finish) => *finishing = true,
            Some(_) => {}
        }
    }
}
