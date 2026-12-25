use puripuly_base::speech::{Outcome, Position, SegmentId, Transcript};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_network::{Frame, SocketError};
use puripuly_recognition::{News, Order, Refusal, Speech};
use serde_json::{Value, json};

use super::PROVIDER;
use crate::failure;
use crate::language::space_between;
use crate::pcm::pcm16;
use crate::session::{Effect, Event, Machine, Mark, Outbox};
use crate::wire::WireEvent;

const NORMAL: u16 = 1000;
const SIGN_OF_LIFE_MS: u64 = 5_000;
const FINISHING_MS: u64 = 1_500;
const ASKING_AGAIN_MS: u64 = 300;
const RATE: f64 = 16_000.0;
const TOLERANCE: usize = 640;
const WORKED_IN_TEN_MS: usize = 192;
const SENT_AT_ONCE_MS: u64 = 250;
const AFTER_SPEECH: usize = 3_200;
const SMALL_LAG_MS: u64 = 100;
const LONGEST_HOLD_MS: u64 = 1_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Opening,
    Ready,
    Leaving,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    Nothing,
    Held { ask: Time, until: Time },
    Finish { until: Time, again: Option<Time> },
    Close { until: Time },
}

#[derive(Clone)]
struct Turn {
    segment: SegmentId,
    settled: String,
    asked: Asked,
    ended: Option<Time>,
    held_ms: u64,
    finalized: u32,
    from: usize,
    spoken: usize,
    covered: usize,
}

#[derive(Clone)]
pub(super) struct Deepgram {
    channel: Channel,
    command: bool,
    summed_up: bool,
    state: State,
    finishing: bool,
    outbox: Outbox,
    sign_of_life: Time,
    turn: Option<Turn>,
    samples: usize,
    behind_since: Option<Time>,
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
            again: true,
        }
    }
}

struct Reading<'a> {
    text: &'a str,
    settled: bool,
    finished: bool,
    speech_final: bool,
    start: Option<f64>,
    duration: Option<f64>,
    words: &'a [Value],
}

impl Reading<'_> {
    fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
    }

    fn end(&self) -> Option<usize> {
        Some(samples(self.start? + self.duration?))
    }

    fn text_after(&self, from: usize) -> &str {
        self.words
            .iter()
            .take_while(|word| {
                let end = word["end"].as_f64();
                end.is_some_and(|end| samples(end) <= from + TOLERANCE)
            })
            .try_fold(self.text, |text, word| {
                let word = word["punctuated_word"].as_str()?;
                text.trim_start().strip_prefix(word)
            })
            .unwrap_or(self.text)
    }
}

impl Deepgram {
    pub(super) fn new(channel: Channel, command: bool) -> Self {
        Self {
            channel,
            command,
            summed_up: false,
            state: State::Opening,
            finishing: false,
            outbox: Outbox::default(),
            sign_of_life: Time::ZERO,
            turn: None,
            samples: 0,
            behind_since: None,
        }
    }

    fn command(&mut self, name: &str, effects: &mut Vec<Effect>) {
        let message = json!({"type": name}).to_string();
        self.outbox.say(Frame::Text(message), None, effects);
    }

    fn catch_up(&mut self, now: Time) {
        self.behind_since.take_if(|opened| {
            let elapsed = now.since(*opened);
            elapsed > SENT_AT_ONCE_MS && worked(elapsed) >= self.samples
        });
    }

    fn lag_ms(&self, now: Time) -> u64 {
        let (Some(opened), Some(turn)) = (self.behind_since, &self.turn) else {
            return 0;
        };
        let needed = (turn.spoken + AFTER_SPEECH).min(self.samples);
        let left = needed.saturating_sub(worked(now.since(opened)));
        let lag_ms = (left * 10).div_ceil(WORKED_IN_TEN_MS) as u64;
        if lag_ms < SMALL_LAG_MS {
            0
        } else {
            lag_ms.min(LONGEST_HOLD_MS)
        }
    }

    fn finalize(&mut self, until: Time, effects: &mut Vec<Effect>) {
        if let Some(turn) = &mut self.turn {
            turn.asked = Asked::Finish { until, again: None };
            turn.finalized = 1;
        }
        self.command("Finalize", effects);
    }

    fn order(&mut self, now: Time, order: Order, effects: &mut Vec<Effect>) {
        match order {
            Order::Begin { segment, .. } => {
                self.turn = Some(Turn {
                    segment,
                    settled: String::new(),
                    asked: Asked::Nothing,
                    ended: None,
                    held_ms: 0,
                    finalized: 0,
                    from: self.samples,
                    spoken: self.samples,
                    covered: self.samples,
                });
            }
            Order::Sound {
                segment: segment @ Some(_),
                block,
            } => {
                let up_to = Position(block.at.0 + block.samples.len() as u64);
                self.catch_up(now);
                self.samples += block.samples.len();
                if block.voiced
                    && let Some(turn) = &mut self.turn
                {
                    turn.spoken = self.samples;
                }
                self.outbox.say(
                    Frame::Binary(pcm16(&block.samples).into()),
                    Some(Mark { segment, up_to }),
                    effects,
                );
            }
            Order::End { .. } => {
                self.catch_up(now);
                let held_ms = self.lag_ms(now);
                if let Some(turn) = &mut self.turn {
                    let until = now.after(FINISHING_MS);
                    turn.ended = Some(now);
                    turn.held_ms = held_ms;
                    turn.asked = Asked::Held {
                        ask: now.after(held_ms),
                        until,
                    };
                    if held_ms == 0 {
                        self.finalize(until, effects);
                    }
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
                self.behind_since = Some(now);
                self.sign_of_life = now.after(SIGN_OF_LIFE_MS);
                effects.push(Effect::News(News::Ready(super::manners())));
            }
            (State::Opening, WireEvent::Refused(error)) => return Err(refused(&error)),
            (State::Ready, WireEvent::Heard(Frame::Text(text))) => {
                return self.message(now, &text, effects);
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
        if polite && asked && (!self.command || self.summed_up) {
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

    fn message(&mut self, now: Time, text: &str, effects: &mut Vec<Effect>) -> Result<(), Lost> {
        let message: Value = serde_json::from_str(text).map_err(|_| Lost::unreadable())?;
        match message.get("type").and_then(Value::as_str) {
            Some("Error") => Err(reported(&message)),
            Some("Results") => match read(&message).ok_or_else(Lost::unreadable)? {
                Some(result) => self.result(now, &result, effects),
                None => Ok(()),
            },
            Some("Metadata") => {
                let asked = self.turn.as_ref().map(|turn| turn.asked);
                self.summed_up |= matches!(asked, Some(Asked::Close { .. }));
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn note(&self, now: Time, result: &Reading) -> String {
        let seconds = |value: Option<f64>| match value {
            Some(value) => format!("{value:.3}"),
            None => "none".to_owned(),
        };
        let shown = |value: Option<u64>| value.map_or("none".to_owned(), |value| value.to_string());
        let sound = |samples: usize| samples as f64 / RATE;
        let turn = self.turn.as_ref();
        format!(
            "[Deepgram] finalize_answer channel={} utterance_id={} held_ms={} finalize_requests={} \
             since_end_ms={} segment_start_s={} speech_end_s={} session_sound_s={} start={} \
             duration={} is_final={} speech_final={} empty={}",
            match self.channel {
                Channel::Own => "self",
                Channel::Peer => "peer",
            },
            shown(turn.map(|turn| turn.segment.number)),
            turn.map_or(0, |turn| turn.held_ms),
            turn.map_or(0, |turn| turn.finalized),
            shown(turn.and_then(|turn| Some(now.since(turn.ended?)))),
            seconds(turn.map(|turn| sound(turn.from))),
            seconds(turn.map(|turn| sound(turn.spoken))),
            seconds(Some(sound(self.samples))),
            seconds(result.start),
            seconds(result.duration),
            result.settled,
            result.speech_final,
            result.is_empty(),
        )
    }

    fn result(
        &mut self,
        now: Time,
        result: &Reading,
        effects: &mut Vec<Effect>,
    ) -> Result<(), Lost> {
        if result.finished {
            effects.push(Effect::Note(self.note(now, result)));
        }
        let end = result.end();
        let Some(turn) = &mut self.turn else {
            let words = !result.is_empty() && (result.settled || result.finished);
            return if words && end.is_none() {
                Err(Lost::unexpected("unclassified"))
            } else {
                Ok(())
            };
        };
        let earlier = end.is_some_and(|end| end <= turn.from + TOLERANCE);
        let text = if earlier {
            ""
        } else {
            result.text_after(turn.from)
        };
        let grown = result.settled && !text.is_empty();
        if grown {
            turn.settled = joined(&turn.settled, text);
        }
        if result.settled || result.finished {
            turn.covered = turn.covered.max(end.unwrap_or(turn.spoken));
        }
        let covered = turn.covered + TOLERANCE >= turn.spoken;
        match &mut turn.asked {
            Asked::Nothing if result.finished && end.is_none() && !result.is_empty() => {
                if grown {
                    effects.push(turn.guess(""));
                }
                return Err(Lost::unexpected("deepgram_finalize_ack_before_seal"));
            }
            asked @ (Asked::Held { .. } | Asked::Finish { .. })
                if covered
                    && (result.finished
                        || result.settled
                            && !matches!(asked, Asked::Finish { again: None, .. })) =>
            {
                self.close_turn(None, effects);
                self.finish(effects);
                return Ok(());
            }
            Asked::Close { .. } if covered && result.finished => {
                self.close_turn(None, effects);
                self.leave(effects);
                return Ok(());
            }
            Asked::Finish { again, .. } if result.finished => {
                again.get_or_insert(now.after(ASKING_AGAIN_MS));
            }
            _ => {}
        }
        if earlier || result.finished && !grown {
            return Ok(());
        }
        if self.channel == Channel::Peer {
            effects.push(turn.guess(if result.settled { "" } else { text }));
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
            Some(Asked::Held { ask, until }) if now >= ask => self.finalize(until, effects),
            Some(Asked::Finish {
                until,
                again: Some(_),
            }) if now >= until => {
                self.close_turn(None, effects);
                self.finish(effects);
                if self.state == State::Leaving {
                    return;
                }
            }
            Some(Asked::Finish { until, again: None }) if now >= until => {
                if let Some(turn) = &mut self.turn {
                    turn.asked = Asked::Close {
                        until: now.after(FINISHING_MS),
                    };
                }
                self.command("CloseStream", effects);
            }
            Some(Asked::Finish {
                until,
                again: Some(again),
            }) if now >= again => {
                if let Some(turn) = &mut self.turn {
                    let pause = ASKING_AGAIN_MS << turn.finalized;
                    turn.finalized += 1;
                    turn.asked = Asked::Finish {
                        until,
                        again: Some(now.after(pause)),
                    };
                }
                self.command("Finalize", effects);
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
        let whole = joined(&self.settled, unsettled);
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
            Some(Asked::Finish { until, again }) => {
                Some(again.map_or(until, |again| again.min(until)))
            }
            Some(Asked::Close { until } | Asked::Held { ask: until, .. }) => Some(until),
            Some(Asked::Nothing) | None => None,
        };
        (self.state == State::Ready)
            .then(|| asked.map_or(self.sign_of_life, |until| until.min(self.sign_of_life)))
    }
}

fn worked(elapsed_ms: u64) -> usize {
    elapsed_ms as usize * WORKED_IN_TEN_MS / 10
}

fn joined(left: &str, right: &str) -> String {
    [left, space_between(left, right), right].concat()
}

fn samples(seconds: f64) -> usize {
    (seconds * RATE).round() as usize
}

fn truthy(value: Option<&Value>) -> bool {
    value.and_then(Value::as_bool).unwrap_or_default()
}

fn read(message: &Value) -> Option<Option<Reading<'_>>> {
    let metadata = message.get("metadata");
    let finished = truthy(message.get("from_finalize"))
        || truthy(metadata.and_then(|metadata| metadata.get("from_finalize")));
    let alternatives = message.get("channel")?.get("alternatives")?.as_array()?;
    let words = alternatives
        .first()
        .and_then(|first| first["words"].as_array());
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
        speech_final: truthy(message.get("speech_final")),
        start: message.get("start").and_then(Value::as_f64),
        duration: message.get("duration").and_then(Value::as_f64),
        words: words.map_or(&[], Vec::as_slice),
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
    let status = message
        .get("status_code")
        .and_then(Value::as_u64)
        .and_then(|status| u16::try_from(status).ok())
        .filter(|status| (100..=599).contains(status));
    let named = label(&["err_code"]).and_then(category);
    let stated = status.map(|status| failure::status_category(PROVIDER, status));
    let mut failure = failure::failure(
        PROVIDER,
        "receive",
        "deepgram_service_error",
        named.or(stated).unwrap_or(FailureCategory::Unknown),
    );
    failure.status = status;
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
        again: named.is_none() && status.is_some_and(failure::passing_status),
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
