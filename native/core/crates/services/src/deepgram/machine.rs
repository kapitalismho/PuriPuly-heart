use puripuly_base::speech::{Outcome, Position, SegmentId, Transcript};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_network::{Frame, SocketError};
use puripuly_recognition::{News, Order, Refusal, Speech};
use serde_json::{Value, json};

use super::PROVIDER;
use crate::failure;
use crate::pcm::pcm16;
use crate::session::{Effect, Event, Machine, Mark, Outbox};
use crate::wire::WireEvent;

const NORMAL: u16 = 1000;
const SIGN_OF_LIFE_MS: u64 = 5_000;
const FINISHING_MS: u64 = 1_500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Opening,
    Ready,
    Leaving,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    Nothing,
    Finish { until: Time },
    Close { until: Time },
}

struct Turn {
    segment: SegmentId,
    settled: String,
    asked: Asked,
}

pub(super) struct Deepgram {
    channel: Channel,
    state: State,
    finishing: bool,
    outbox: Outbox,
    sign_of_life: Time,
    turn: Option<Turn>,
}

pub(super) struct Lost {
    pub failure: Failure,
    again: bool,
}

impl Lost {
    fn unreadable() -> Self {
        let category = FailureCategory::Provider;
        Self {
            failure: failure::failure(PROVIDER, "protocol", "deepgram_protocol_failed", category),
            again: false,
        }
    }

    fn unexpected(cause: &str) -> Self {
        Self {
            failure: failure::failure(PROVIDER, "receive", cause, FailureCategory::Unknown),
            again: false,
        }
    }
}

struct Reading<'a> {
    text: &'a str,
    settled: bool,
    finished: bool,
}

impl Deepgram {
    pub(super) fn new(channel: Channel) -> Self {
        Self {
            channel,
            state: State::Opening,
            finishing: false,
            outbox: Outbox::default(),
            sign_of_life: Time::ZERO,
            turn: None,
        }
    }

    fn command(&mut self, name: &str, effects: &mut Vec<Effect>) {
        let message = json!({"type": name}).to_string();
        self.outbox.say(Frame::Text(message), None, effects);
    }

    fn order(&mut self, now: Time, order: Order, effects: &mut Vec<Effect>) {
        match order {
            Order::Begin { segment, .. } => {
                self.turn = Some(Turn {
                    segment,
                    settled: String::new(),
                    asked: Asked::Nothing,
                });
            }
            Order::Sound {
                segment: segment @ Some(_),
                block,
            } => {
                let up_to = Position(block.at.0 + block.samples.len() as u64);
                self.outbox.say(
                    Frame::Binary(pcm16(&block.samples).into()),
                    Some(Mark { segment, up_to }),
                    effects,
                );
            }
            Order::End { .. } => {
                if let Some(turn) = &mut self.turn {
                    turn.asked = Asked::Finish {
                        until: now.after(FINISHING_MS),
                    };
                    self.command("Finalize", effects);
                }
            }
            Order::Finish => {
                self.finishing = true;
                self.finish(effects);
            }
            Order::Close => self.leave(effects),
            Order::Sound { segment: None, .. }
            | Order::Wanted { .. }
            | Order::Join { .. }
            | Order::Interrupted(_) => {}
        }
    }

    fn finish(&mut self, effects: &mut Vec<Effect>) {
        if self.finishing && self.turn.is_none() {
            self.leave(effects);
        }
    }

    fn leave(&mut self, effects: &mut Vec<Effect>) {
        self.state = State::Leaving;
        self.turn = None;
        effects.push(Effect::Hang(NORMAL));
    }

    fn fail(&mut self, lost: Lost, effects: &mut Vec<Effect>) {
        effects.push(Effect::News(News::Lost(Refusal {
            failure: lost.failure,
            again: lost.again,
            rest: None,
        })));
        self.leave(effects);
    }

    fn wire(&mut self, now: Time, event: WireEvent, effects: &mut Vec<Effect>) -> Result<(), Lost> {
        match (self.state, event) {
            (State::Opening, WireEvent::Opened) => {
                self.state = State::Ready;
                self.sign_of_life = now.after(SIGN_OF_LIFE_MS);
                effects.push(Effect::News(News::Ready(super::manners())));
            }
            (State::Opening, WireEvent::Refused(error)) => return Err(refused(&error)),
            (State::Ready, WireEvent::Heard(Frame::Text(text))) => {
                return self.message(&text, effects);
            }
            (State::Ready, WireEvent::Lost { writing, error }) => {
                return self.lost(writing, &error, effects);
            }
            (_, WireEvent::Said) => self.outbox.said(effects),
            (_, WireEvent::Gone) => effects.push(Effect::End),
            _ => {}
        }
        Ok(())
    }

    fn lost(
        &mut self,
        writing: bool,
        error: &SocketError,
        effects: &mut Vec<Effect>,
    ) -> Result<(), Lost> {
        let polite = matches!(error, SocketError::Closed(closed) if matches!(closed.code, Some(1000 | 1001)));
        let asked = matches!(
            &self.turn,
            Some(Turn {
                asked: Asked::Close { .. },
                ..
            })
        );
        if polite && asked {
            self.close_turn(None, effects);
            self.leave(effects);
            return Ok(());
        }
        let (operation, cause) = match () {
            () if polite => ("receive", "deepgram_connection_closed"),
            () if writing => ("send", "deepgram_write_failed"),
            () => ("receive", "deepgram_transport_error"),
        };
        Err(Lost {
            failure: failure::socket(PROVIDER, operation, cause, error),
            again: polite || failure::passing(error),
        })
    }

    fn message(&mut self, text: &str, effects: &mut Vec<Effect>) -> Result<(), Lost> {
        let message: Value = serde_json::from_str(text).map_err(|_| Lost::unreadable())?;
        match message.get("type").and_then(Value::as_str) {
            Some("Error") => Err(reported(&message)),
            Some("Results") => match read(&message).ok_or_else(Lost::unreadable)? {
                Some(result) => self.result(&result, effects),
                None => Ok(()),
            },
            _ => Ok(()),
        }
    }

    fn result(&mut self, result: &Reading, effects: &mut Vec<Effect>) -> Result<(), Lost> {
        let Some(turn) = &mut self.turn else {
            return if result.settled || result.finished {
                Err(Lost::unexpected("unclassified"))
            } else {
                Ok(())
            };
        };
        let grown = result.settled && !result.text.is_empty();
        if grown {
            turn.settled.push_str(result.text);
        }
        if result.finished {
            return match turn.asked {
                Asked::Nothing => {
                    if grown {
                        effects.push(turn.guess(""));
                    }
                    Err(Lost::unexpected("deepgram_finalize_ack_before_seal"))
                }
                Asked::Finish { .. } => {
                    self.close_turn(None, effects);
                    self.finish(effects);
                    Ok(())
                }
                Asked::Close { .. } => {
                    self.close_turn(None, effects);
                    self.leave(effects);
                    Ok(())
                }
            };
        }
        if self.channel == Channel::Peer {
            effects.push(turn.guess(if result.settled { "" } else { result.text }));
        } else if grown {
            effects.push(turn.guess(""));
        }
        Ok(())
    }

    fn close_turn(&mut self, failure: Option<Failure>, effects: &mut Vec<Effect>) {
        let Some(turn) = self.turn.take() else {
            return;
        };
        let transcript = Transcript {
            text: turn.settled.trim().into(),
            ..Transcript::default()
        };
        let outcome = match (failure, transcript.text.is_empty()) {
            (None, false) => Outcome::Final(transcript),
            (None, true) => Outcome::Empty,
            (Some(failure), false) => Outcome::Partial(transcript, failure),
            (Some(failure), true) => Outcome::Failed(failure),
        };
        effects.push(Effect::News(News::Closed {
            speech: Speech::Segment(turn.segment),
            outcome,
            joined: Vec::new(),
        }));
    }

    fn tick(&mut self, now: Time, effects: &mut Vec<Effect>) {
        match self.turn.as_ref().map(|turn| turn.asked) {
            Some(Asked::Finish { until }) if now >= until => {
                if let Some(turn) = &mut self.turn {
                    turn.asked = Asked::Close {
                        until: now.after(FINISHING_MS),
                    };
                }
                self.command("CloseStream", effects);
            }
            Some(Asked::Close { until }) if now >= until => {
                let category = FailureCategory::Unknown;
                let cause = "deepgram_finalize_ack_missing";
                let failure = failure::failure(PROVIDER, "seal", cause, category);
                self.close_turn(Some(failure), effects);
                self.leave(effects);
                return;
            }
            _ => {}
        }
        if now >= self.sign_of_life {
            self.sign_of_life = now.after(SIGN_OF_LIFE_MS);
            self.command("KeepAlive", effects);
        }
    }
}

impl Turn {
    fn guess(&self, unsettled: &str) -> Effect {
        let gap = if self.settled.is_empty() || unsettled.is_empty() {
            ""
        } else {
            " "
        };
        let whole = [self.settled.as_str(), gap, unsettled].concat();
        let from = whole.len() - whole.trim_start().len();
        Effect::News(News::Guess {
            speech: Speech::Segment(self.segment),
            transcript: Transcript {
                text: whole.trim().into(),
                ..Transcript::default()
            },
            settled: self.settled.trim_end().len().saturating_sub(from),
            early: false,
        })
    }
}

impl Machine for Deepgram {
    fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Wire(event) => {
                if let Err(lost) = self.wire(now, event, &mut effects) {
                    self.fail(lost, &mut effects);
                }
            }
            _ if self.state == State::Leaving => {}
            Event::Order(order) => self.order(now, order, &mut effects),
            Event::Tick => self.tick(now, &mut effects),
        }
        effects
    }

    fn wake(&self) -> Option<Time> {
        let asked = match self.turn.as_ref().map(|turn| turn.asked) {
            Some(Asked::Finish { until } | Asked::Close { until }) => Some(until),
            Some(Asked::Nothing) | None => None,
        };
        (self.state == State::Ready)
            .then(|| asked.map_or(self.sign_of_life, |until| until.min(self.sign_of_life)))
    }
}

fn truthy(value: Option<&Value>) -> bool {
    value.and_then(Value::as_bool).unwrap_or_default()
}

fn read(message: &Value) -> Option<Option<Reading<'_>>> {
    let metadata = message.get("metadata");
    let finished = truthy(message.get("from_finalize"))
        || truthy(metadata.and_then(|metadata| metadata.get("from_finalize")));
    let alternatives = message.get("channel")?.get("alternatives")?.as_array()?;
    let text = match alternatives.first().map(|first| first.get("transcript")) {
        Some(Some(Value::String(text))) => text.as_str(),
        Some(None | Some(Value::Null)) => "",
        Some(Some(_)) => return None,
        None if finished => "",
        None => return Some(None),
    };
    Some(Some(Reading {
        text,
        settled: truthy(message.get("is_final")),
        finished,
    }))
}

fn category(code: &str) -> Option<FailureCategory> {
    match code {
        "ASR_PAYMENT_REQUIRED" => Some(FailureCategory::Quota),
        "INVALID_AUTH" => Some(FailureCategory::Authentication),
        "INSUFFICIENT_PERMISSIONS" => Some(FailureCategory::Authentication),
        _ => None,
    }
}

fn reported(message: &Value) -> Lost {
    let label = |names: &[&str]| {
        names
            .iter()
            .filter_map(|name| message.get(name)?.as_str())
            .find(|label| {
                (1..=64).contains(&label.len())
                    && label
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
            })
    };
    let mut failure = failure::failure(
        PROVIDER,
        "receive",
        "deepgram_service_error",
        label(&["err_code"])
            .and_then(category)
            .unwrap_or(FailureCategory::Unknown),
    );
    for (field, names) in [
        ("deepgram_code", &["err_code", "code", "variant"][..]),
        ("provider_code", &["code", "variant"]),
        ("provider_request_id", &["request_id"]),
    ] {
        if let Some(label) = label(names) {
            failure = failure.with(field, label);
        }
    }
    Lost {
        failure,
        again: false,
    }
}

pub(super) fn refused(error: &SocketError) -> Lost {
    let mut failure = failure::socket(PROVIDER, "readiness", "provider_not_ready", error);
    if let SocketError::Refused { body, .. } = error
        && let Ok(body) = serde_json::from_str::<Value>(body)
        && let Some(code) = body.get("err_code").and_then(Value::as_str)
        && let Some(category) = category(code)
    {
        failure.category = category;
        failure = failure.with("deepgram_code", code);
    }
    Lost {
        failure,
        again: failure::passing(error),
    }
}
