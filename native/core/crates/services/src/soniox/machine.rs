use std::collections::VecDeque;
use std::sync::Arc;

use puripuly_base::speech::{Boundary, Outcome, Position, SegmentId};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_network::{Frame, SocketError};
use puripuly_recognition::{Manners, News, Order, Refusal, Speech};
use serde_json::{Map, Value, json};
use url::Url;

use super::PROVIDER;
use super::assembly::{Assembly, Hearing, Token, Voice};
use crate::failure;
use crate::pcm::pcm16;
use crate::session::{Effect, Event, Machine, Mark, Outbox};
use crate::wire::WireEvent;

const NORMAL: u16 = 1000;
const FOR_NOW: u16 = 4000;
const PADDING_BYTES: usize = 6_400;
const PADDED_PAUSE_MS: std::ops::Range<u64> = 4_000..7_000;
const MOST_TOKENS: usize = 16_384;
const MOST_REQUESTS: usize = 512;
const MOST_BYTES: usize = 512 * 1024;
const RESCUE_MS: u64 = 2_500;
const ATTEMPT_MS: u64 = 1_000;
const ATTEMPTS: u8 = 2;
const REMEMBERED_MS: u64 = 20_000;
const LATE_PONG_MS: u64 = 250;
const FIRST_PONG_MS: u64 = 5_000;

#[derive(Clone)]
pub(super) struct Setup {
    pub channel: Channel,
    pub command: bool,
    pub scope: Arc<str>,
    pub hearing: Hearing,
    pub endpoint: Url,
    pub greeting: String,
    pub ping_ms: u64,
    pub manners: Manners,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Opening,
    Ready,
    Dropping,
    Resuming { until: Time },
    Leaving,
}

#[derive(Clone)]
struct Request {
    frame: Frame,
    mark: Option<Mark>,
}

impl Request {
    fn bytes(&self) -> usize {
        match &self.frame {
            Frame::Text(text) => text.len(),
            Frame::Binary(bytes) => bytes.len(),
        }
    }
}

#[derive(Clone)]
struct Offer {
    token: String,
    url: Url,
}

#[derive(Clone)]
struct Rescue {
    until: Time,
    attempts: u8,
}

#[derive(Clone, Copy)]
struct Ping {
    number: u64,
    sent: u64,
    until: Time,
    first: bool,
}

#[derive(Clone)]
struct Turn {
    segment: SegmentId,
    assembly: Assembly,
    unsettled: bool,
    asked: Option<Time>,
}

#[derive(Clone)]
pub(super) struct Soniox {
    setup: Setup,
    state: State,
    wired: bool,
    finishing: bool,
    outbox: Outbox,
    offer: Option<Offer>,
    unnumbered: bool,
    answered: u64,
    sent: u64,
    known: u64,
    unsure: VecDeque<Request>,
    unsure_bytes: usize,
    waiting: VecDeque<Request>,
    rescue: Option<Rescue>,
    opened: Time,
    heard: Option<Time>,
    pings: u64,
    next_ping: Time,
    pong: Option<Ping>,
    turn: Option<Turn>,
}

struct Fault {
    cause: &'static str,
    detail: &'static str,
    code: Option<u32>,
    again: bool,
    error: Option<SocketError>,
}

impl Fault {
    fn new(cause: &'static str) -> Self {
        Self {
            cause,
            detail: "none",
            code: None,
            again: true,
            error: None,
        }
    }

    fn unclear(detail: &'static str) -> Self {
        Self {
            detail,
            again: false,
            ..Self::new("soniox_protocol_ambiguity")
        }
    }
}

impl Soniox {
    pub(super) fn new(setup: Setup) -> Self {
        Self {
            setup,
            state: State::Opening,
            wired: true,
            finishing: false,
            outbox: Outbox::default(),
            offer: None,
            unnumbered: false,
            answered: 0,
            sent: 0,
            known: 0,
            unsure: VecDeque::new(),
            unsure_bytes: 0,
            waiting: VecDeque::new(),
            rescue: None,
            opened: Time::ZERO,
            heard: None,
            pings: 0,
            next_ping: Time::ZERO,
            pong: None,
            turn: None,
        }
    }

    fn order(&mut self, now: Time, order: Order, effects: &mut Vec<Effect>) -> Result<(), Fault> {
        match order {
            Order::Begin { segment, .. } => {
                self.turn = Some(Turn {
                    segment,
                    assembly: Assembly::default(),
                    unsettled: false,
                    asked: None,
                });
            }
            Order::Sound {
                segment: segment @ Some(_),
                block,
            } => {
                let up_to = Position(block.at.0 + block.samples.len() as u64);
                return self.request(
                    Request {
                        frame: Frame::Binary(pcm16(&block.samples).into()),
                        mark: Some(Mark { segment, up_to }),
                    },
                    effects,
                );
            }
            Order::End {
                boundary,
                length_ms,
                ..
            } => {
                if let Some(turn) = &mut self.turn {
                    turn.asked = Some(now);
                }
                if self.padded(boundary, length_ms) {
                    self.request(
                        Request {
                            frame: Frame::Binary(vec![0; PADDING_BYTES].into()),
                            mark: None,
                        },
                        effects,
                    )?;
                }
                return self.request(
                    Request {
                        frame: Frame::Text(json!({"type": "finalize"}).to_string()),
                        mark: None,
                    },
                    effects,
                );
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
        Ok(())
    }

    fn padded(&self, boundary: Boundary, length_ms: u64) -> bool {
        self.setup.command
            || self.setup.channel == Channel::Peer
                && match boundary {
                    Boundary::Deadline => true,
                    Boundary::Pause => PADDED_PAUSE_MS.contains(&length_ms),
                    Boundary::Silence | Boundary::Interrupted | Boundary::SourceEnded => false,
                }
    }

    fn finish(&mut self, effects: &mut Vec<Effect>) {
        if self.finishing && self.turn.is_none() {
            self.leave(effects);
        }
    }

    fn leave(&mut self, effects: &mut Vec<Effect>) {
        let code = match self.state {
            State::Dropping | State::Resuming { .. } => FOR_NOW,
            State::Opening | State::Ready | State::Leaving => NORMAL,
        };
        self.part(code, effects);
    }

    fn part(&mut self, code: u16, effects: &mut Vec<Effect>) {
        self.state = State::Leaving;
        self.turn = None;
        effects.push(if self.wired {
            Effect::Hang(code)
        } else {
            Effect::End
        });
    }

    fn fail(&mut self, now: Time, fault: Fault, effects: &mut Vec<Effect>) {
        effects.push(Effect::Note(self.note(now, &fault)));
        let refusal = Refusal {
            failure: self.failure(&fault),
            again: fault.again,
            rest: None,
        };
        effects.push(Effect::News(News::Lost(refusal)));
        if fault.cause == "soniox_connection_replaced" {
            self.part(FOR_NOW, effects);
        } else {
            self.leave(effects);
        }
    }

    fn failure(&self, fault: &Fault) -> Failure {
        if self.state == State::Opening
            && let Some(error) = &fault.error
        {
            return failure::socket(PROVIDER, "readiness", fault.cause, error);
        }
        let operation = match trigger(fault.cause) {
            "protocol_error" => "protocol",
            _ => "receive",
        };
        if let Some(code) = fault.code {
            let mut failure =
                failure::failure(PROVIDER, operation, fault.cause, code_category(code))
                    .with("provider_code", code);
            failure.status = http_status(code);
            return failure;
        }
        if let Some(error) = &fault.error {
            return failure::socket(PROVIDER, operation, fault.cause, error);
        }
        let category = match fault.cause {
            "soniox_protocol_ambiguity" => FailureCategory::Provider,
            "soniox_reconnect_offer_timeout"
            | "soniox_reconnect_timeout"
            | "soniox_keepalive_failed" => FailureCategory::Timeout,
            _ => FailureCategory::Unknown,
        };
        failure::failure(PROVIDER, operation, fault.cause, category)
    }

    fn note(&self, now: Time, fault: &Fault) -> String {
        let close = match &fault.error {
            Some(SocketError::Closed(closed)) => closed.code,
            _ => None,
        };
        self.summary(
            now,
            trigger(fault.cause),
            fault.cause,
            fault.detail,
            fault.code,
            close,
        )
    }

    fn summary(
        &self,
        now: Time,
        trigger: &str,
        reason: &str,
        detail: &str,
        code: Option<u32>,
        close: Option<u16>,
    ) -> String {
        let shown = |value: Option<u64>| value.map_or("none".to_owned(), |value| value.to_string());
        let segment = self.turn.as_ref().map(|turn| turn.segment.number);
        let asked = self.turn.as_ref().and_then(|turn| turn.asked);
        format!(
            "[Soniox] {} channel={} utterance_id={} epoch={} trigger={trigger} reason={reason} \
             session_age_ms={} diarization={} finalize_requested={} \
             since_finalize_requested_ms={} protocol_detail={detail} last_rx_age_ms={} \
             server_error_code={} ws_close_code={}",
            if self.turn.is_some() {
                "turn_end"
            } else {
                "session_fault"
            },
            match self.setup.channel {
                Channel::Own => "self",
                Channel::Peer => "peer",
            },
            shown(segment),
            self.setup.scope,
            now.since(self.opened),
            self.setup.hearing.speakers,
            asked.is_some(),
            shown(asked.map(|asked| now.since(asked))),
            shown(self.heard.map(|heard| now.since(heard))),
            shown(code.map(u64::from)),
            shown(close.map(u64::from)),
        )
    }

    fn request(&mut self, request: Request, effects: &mut Vec<Effect>) -> Result<(), Fault> {
        if self.state != State::Ready {
            self.waiting.push_back(request);
            return Ok(());
        }
        let bytes = request.bytes();
        if !self.unnumbered
            && (self.unsure.len() >= MOST_REQUESTS || self.unsure_bytes + bytes > MOST_BYTES)
        {
            return Err(Fault::new("soniox_replay_buffer_overflow"));
        }
        self.outbox
            .say(request.frame.clone(), request.mark, effects);
        if !self.unnumbered {
            self.sent += 1;
            self.unsure_bytes += bytes;
            self.unsure.push_back(request);
        }
        Ok(())
    }

    fn known(&mut self, request: u64) {
        while self.known < request
            && let Some(sure) = self.unsure.pop_front()
        {
            self.unsure_bytes -= sure.bytes();
            self.known += 1;
        }
    }

    fn lost(
        &mut self,
        now: Time,
        cause: &'static str,
        error: Option<SocketError>,
    ) -> Result<Time, Fault> {
        let again = error.as_ref().is_none_or(passing);
        let fault = Fault {
            again,
            error,
            ..Fault::new(cause)
        };
        let Some(heard) = self.heard.filter(|_| again && self.offer.is_some()) else {
            return Err(fault);
        };
        let rescue = self.rescue.get_or_insert(Rescue {
            until: now.after(RESCUE_MS).min(heard.after(REMEMBERED_MS)),
            attempts: ATTEMPTS,
        });
        if now >= rescue.until {
            return Err(Fault::new("soniox_reconnect_timeout"));
        }
        self.outbox = Outbox::default();
        self.pong = None;
        self.state = State::Dropping;
        Ok(rescue.until)
    }

    fn drop_line(&mut self, now: Time, effects: &mut Vec<Effect>) -> Result<(), Fault> {
        self.lost(now, "soniox_keepalive_failed", None)?;
        effects.push(Effect::Hang(FOR_NOW));
        Ok(())
    }

    fn attempt(&mut self, now: Time, effects: &mut Vec<Effect>) -> Result<(), Fault> {
        let (Some(rescue), Some(offer)) = (&mut self.rescue, &self.offer) else {
            return Ok(());
        };
        if now >= rescue.until {
            return Err(Fault::new("soniox_reconnect_timeout"));
        }
        if rescue.attempts == 0 {
            return Err(Fault::new("soniox_reconnect_exhausted"));
        }
        rescue.attempts -= 1;
        self.state = State::Resuming {
            until: now.after(ATTEMPT_MS).min(rescue.until),
        };
        self.wired = true;
        effects.push(Effect::Open(offer.url.clone()));
        Ok(())
    }

    fn wire(
        &mut self,
        now: Time,
        event: WireEvent,
        effects: &mut Vec<Effect>,
    ) -> Result<(), Fault> {
        match (self.state, event) {
            (State::Opening, WireEvent::Opened) => {
                self.state = State::Ready;
                self.opened = now;
                self.next_ping = now.after(self.setup.ping_ms);
                self.outbox
                    .say(Frame::Text(self.setup.greeting.clone()), None, effects);
                effects.push(Effect::News(News::Ready(self.setup.manners.clone())));
                self.flush(effects)?;
            }
            (State::Opening, WireEvent::Refused(error)) => {
                return Err(Fault {
                    again: match &error {
                        SocketError::Refused { status, .. } => retried(*status),
                        error => failure::passing(error),
                    },
                    error: Some(error),
                    ..Fault::new("provider_not_ready")
                });
            }
            (State::Resuming { .. }, WireEvent::Opened) => {
                let token = self.offer.as_ref().map(|offer| &offer.token);
                let message = json!({
                    "type": "reconnect",
                    "reconnect_token": token,
                    "last_seq": self.answered,
                });
                self.outbox
                    .say(Frame::Text(message.to_string()), None, effects);
            }
            (State::Resuming { .. }, WireEvent::Refused(SocketError::Refused { status, .. }))
                if !retried(status) && !matches!(status, 502 | 504) =>
            {
                return Err(Fault {
                    code: Some(status.into()),
                    again: matches!(status, 404 | 410),
                    ..Fault::new("soniox_reconnect_refused")
                });
            }
            (State::Resuming { .. }, WireEvent::Refused(_) | WireEvent::Lost { .. }) => {
                self.outbox = Outbox::default();
                self.state = State::Dropping;
            }
            (State::Resuming { .. }, WireEvent::Heard(frame)) => {
                self.resumed(now, &frame, effects)?;
            }
            (State::Ready, WireEvent::Heard(frame)) => {
                self.heard = Some(now);
                self.message(now, &frame, effects)?;
            }
            (State::Ready, WireEvent::Lost { writing, error }) => {
                let cause = match &error {
                    _ if writing => "soniox_write_failed",
                    SocketError::Closed(closed) if matches!(closed.code, Some(1000 | 1001)) => {
                        "soniox_connection_ended"
                    }
                    _ => "soniox_receive_failed",
                };
                self.lost(now, cause, Some(error))?;
            }
            (_, WireEvent::Said) => self.outbox.said(effects),
            (State::Dropping, WireEvent::Gone) => {
                self.wired = false;
                self.attempt(now, effects)?;
            }
            (State::Leaving, WireEvent::Gone) => {
                self.wired = false;
                effects.push(Effect::End);
            }
            (_, WireEvent::Gone) => self.wired = false,
            _ => {}
        }
        Ok(())
    }

    fn flush(&mut self, effects: &mut Vec<Effect>) -> Result<(), Fault> {
        std::mem::take(&mut self.waiting)
            .into_iter()
            .try_for_each(|request| self.request(request, effects))
    }

    fn resumed(
        &mut self,
        now: Time,
        frame: &Frame,
        effects: &mut Vec<Effect>,
    ) -> Result<(), Fault> {
        const UNCLEAR: &str = "invalid_reconnect_response";
        let reply = object(frame).ok_or(Fault::unclear(UNCLEAR))?;
        if failed(&reply) {
            return Err(match reply.get("error_type").and_then(Value::as_str) {
                Some("connection_replaced") => Fault::new("soniox_connection_replaced"),
                Some("reconnect_failed") => Fault::new("soniox_reconnect_refused"),
                _ => refusal(&reply),
            });
        }
        let token = reply.get("reconnect_token").and_then(Value::as_str);
        let request = reply.get("last_request").and_then(Value::as_u64);
        let (Some(offer), Some("reconnected"), Some(token), Some(request)) = (
            &mut self.offer,
            reply.get("type").and_then(Value::as_str),
            token.filter(|token| !token.is_empty()),
            request.filter(|request| (self.known..=self.sent).contains(request)),
        ) else {
            return Err(Fault::unclear(UNCLEAR));
        };
        token.clone_into(&mut offer.token);
        self.heard = Some(now);
        self.state = State::Ready;
        self.next_ping = now;
        self.known(request);
        for request in &self.unsure {
            self.outbox.say(request.frame.clone(), None, effects);
        }
        self.flush(effects)
    }

    fn control(&mut self, message: &Map<String, Value>) -> Result<bool, Fault> {
        match message.get("type").and_then(Value::as_str) {
            Some("reconnect") => {
                let text = |key| message.get(key).and_then(Value::as_str);
                let token = text("reconnect_token").filter(|token| !token.is_empty());
                let url = text("reconnect_url")
                    .and_then(|url| Url::parse(url).ok())
                    .filter(|url| same_origin(&self.setup.endpoint, url));
                let (Some(token), Some(url), None, false) =
                    (token, url, &self.offer, self.unnumbered)
                else {
                    return Err(Fault::unclear("invalid_reconnect_offer"));
                };
                self.offer = Some(Offer {
                    token: token.to_owned(),
                    url,
                });
                Ok(true)
            }
            Some("pong") => {
                let number = message.get("id").and_then(Value::as_u64);
                if let Some(ping) = self.pong.take_if(|ping| Some(ping.number) == number) {
                    self.known(ping.sent);
                    self.rescue = None;
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn message(
        &mut self,
        now: Time,
        frame: &Frame,
        effects: &mut Vec<Effect>,
    ) -> Result<(), Fault> {
        let message = object(frame).ok_or(Fault::unclear("invalid_json"))?;
        if self.control(&message)? {
            return Ok(());
        }
        if message.get("error_type").and_then(Value::as_str) == Some("connection_replaced") {
            return Err(Fault::new("soniox_connection_replaced"));
        }
        let failed = failed(&message);
        if self.offer.is_some() && (message.contains_key("seq") || !failed) {
            match message.get("seq").and_then(Value::as_u64) {
                Some(number) if number > 0 && number <= self.answered => return Ok(()),
                Some(number) if number == self.answered + 1 => {
                    self.answered = number;
                    self.rescue = None;
                }
                _ => return Err(Fault::unclear("invalid_response_sequence")),
            }
        }
        if failed {
            return Err(refusal(&message));
        }
        if self.offer.is_none()
            && !self.unnumbered
            && !message.contains_key("seq")
            && message.contains_key("tokens")
        {
            self.unnumbered = true;
            self.known(self.sent);
        }
        let tokens = match message.get("tokens") {
            None | Some(Value::Null) => &[][..],
            Some(Value::Array(tokens)) => tokens,
            Some(_) => return Err(Fault::unclear("invalid_tokens_shape")),
        };
        self.tokens(now, tokens, effects)?;
        if message.get("finished") == Some(&Value::Bool(true)) {
            return Err(Fault::new("soniox_stream_finished"));
        }
        Ok(())
    }

    fn tokens(
        &mut self,
        now: Time,
        tokens: &[Value],
        effects: &mut Vec<Effect>,
    ) -> Result<(), Fault> {
        let mut unsettled = String::new();
        let mut grown = false;
        let mut read = Ok(());
        for token in tokens {
            read = self.token(now, token, &mut unsettled, &mut grown, effects);
            if read.is_err() {
                break;
            }
        }
        if let Some(turn) = &mut self.turn {
            let peer = self.setup.channel == Channel::Peer;
            let shown = if peer { unsettled.as_str() } else { "" };
            if grown || peer && (turn.unsettled || !unsettled.is_empty()) {
                turn.unsettled = !shown.is_empty();
                let (transcript, settled) =
                    turn.assembly
                        .transcript(shown, self.setup.hearing, &self.setup.scope);
                effects.push(Effect::News(News::Guess {
                    speech: Speech::Segment(turn.segment),
                    transcript,
                    settled,
                    early: false,
                }));
            }
        }
        if read.is_ok() {
            self.finish(effects);
        }
        read
    }

    fn token(
        &mut self,
        now: Time,
        token: &Value,
        unsettled: &mut String,
        grown: &mut bool,
        effects: &mut Vec<Effect>,
    ) -> Result<(), Fault> {
        let token = token
            .as_object()
            .ok_or(Fault::unclear("invalid_token_shape"))?;
        let text = token
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match (token.get("is_final") == Some(&Value::Bool(true)), text) {
            (_, "<end>") | (false, "<fin>") => {}
            (false, text) => unsettled.push_str(text),
            (true, "<fin>") => self.ended(now, effects)?,
            (true, text) => {
                let hearing = self.setup.hearing;
                let turn = self.turn.as_mut().ok_or(Fault {
                    again: false,
                    ..Fault::new("soniox_idle_authoritative_text")
                })?;
                if turn.assembly.tokens() >= MOST_TOKENS {
                    return Err(Fault {
                        again: false,
                        ..Fault::new("soniox_token_buffer_overflow")
                    });
                }
                turn.assembly.push(read(token, text, hearing));
                *grown = true;
            }
        }
        Ok(())
    }

    fn ended(&mut self, now: Time, effects: &mut Vec<Effect>) -> Result<(), Fault> {
        match &self.turn {
            None => return Err(Fault::unclear("fin_without_turn")),
            Some(turn) if turn.asked.is_none() => return Err(Fault::unclear("fin_before_seal")),
            Some(_) => {}
        }
        effects.push(Effect::Note(
            self.summary(now, "fin", "none", "none", None, None),
        ));
        if let Some(turn) = self.turn.take() {
            let (transcript, _) =
                turn.assembly
                    .transcript("", self.setup.hearing, &self.setup.scope);
            effects.push(Effect::News(News::Closed {
                speech: Speech::Segment(turn.segment),
                outcome: if transcript.text.is_empty() {
                    Outcome::Empty
                } else {
                    Outcome::Final(transcript)
                },
                joined: Vec::new(),
            }));
        }
        Ok(())
    }

    fn tick(&mut self, now: Time, effects: &mut Vec<Effect>) -> Result<(), Fault> {
        match self.state {
            State::Ready => match self.pong {
                Some(ping) if now >= ping.until => {
                    if ping.first && self.heard.is_none() {
                        return Err(Fault::new("soniox_reconnect_offer_timeout"));
                    }
                    self.drop_line(now, effects)
                }
                None if now >= self.next_ping => {
                    self.ping(now, effects);
                    Ok(())
                }
                _ => Ok(()),
            },
            State::Dropping
                if self
                    .rescue
                    .as_ref()
                    .is_some_and(|rescue| now >= rescue.until) =>
            {
                Err(Fault::new("soniox_reconnect_timeout"))
            }
            State::Resuming { until } if now >= until => {
                self.outbox = Outbox::default();
                self.state = State::Dropping;
                effects.push(Effect::Hang(FOR_NOW));
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn ping(&mut self, now: Time, effects: &mut Vec<Effect>) {
        self.pings += 1;
        self.next_ping = now.after(self.setup.ping_ms);
        let first = self.heard.is_none();
        self.pong = Some(Ping {
            number: self.pings,
            sent: self.sent,
            until: if first {
                now.after(FIRST_PONG_MS)
            } else {
                self.next_ping.after(LATE_PONG_MS)
            },
            first,
        });
        let message = json!({"type": "ping", "id": self.pings});
        self.outbox
            .say(Frame::Text(message.to_string()), None, effects);
    }
}

impl Machine for Soniox {
    fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        let result = match event {
            Event::Wire(event) => self.wire(now, event, &mut effects),
            _ if self.state == State::Leaving => Ok(()),
            Event::Order(order) => self.order(now, order, &mut effects),
            Event::Tick => self.tick(now, &mut effects),
        };
        if let Err(fault) = result
            && self.state != State::Leaving
        {
            self.fail(now, fault, &mut effects);
        }
        effects
    }

    fn wake(&self) -> Option<Time> {
        match self.state {
            State::Ready => Some(self.pong.map_or(self.next_ping, |ping| ping.until)),
            State::Dropping => self.rescue.as_ref().map(|rescue| rescue.until),
            State::Resuming { until } => Some(until),
            State::Opening | State::Leaving => None,
        }
    }
}

fn trigger(cause: &str) -> &'static str {
    match cause {
        "soniox_request_failed" => "provider_error",
        "soniox_protocol_ambiguity"
        | "soniox_idle_authoritative_text"
        | "soniox_token_buffer_overflow" => "protocol_error",
        _ => "transport_error",
    }
}

fn code_category(code: u32) -> FailureCategory {
    match code {
        401 => FailureCategory::Authentication,
        403 => FailureCategory::Authorization,
        408 => FailureCategory::Timeout,
        429 => FailureCategory::RateLimit,
        500 | 502 | 503 | 504 => FailureCategory::Unavailable,
        _ => FailureCategory::Unknown,
    }
}

fn http_status(code: u32) -> Option<u16> {
    u16::try_from(code)
        .ok()
        .filter(|status| (100..=599).contains(status))
}

fn retried(status: u16) -> bool {
    matches!(status, 408 | 413 | 429 | 500 | 503)
}

fn passing(error: &SocketError) -> bool {
    match error {
        SocketError::Closed(closed) => closed
            .code
            .is_none_or(|code| matches!(code, 1000 | 1001 | 1006 | 1011..=1013)),
        SocketError::Refused { .. } | SocketError::Transport(_) => true,
    }
}

fn object(frame: &Frame) -> Option<Map<String, Value>> {
    match frame {
        Frame::Text(text) => serde_json::from_str(text),
        Frame::Binary(bytes) => serde_json::from_slice(bytes),
    }
    .ok()
}

fn failed(message: &Map<String, Value>) -> bool {
    ["error", "error_code", "error_type"]
        .iter()
        .any(|key| message.contains_key(*key))
}

fn refusal(message: &Map<String, Value>) -> Fault {
    let code = match message.get("error_code") {
        Some(Value::Number(number)) => number.as_u64().and_then(|code| code.try_into().ok()),
        Some(Value::String(text)) if text.bytes().all(|byte| byte.is_ascii_digit()) => {
            text.parse().ok()
        }
        _ => None,
    };
    let expected: &[&str] = match code {
        Some(408) => &["request_timeout"],
        Some(413) => &["max_duration_reached"],
        Some(429) => &["limit_exceeded", "max_concurrent_connections_reached"],
        Some(500) => &["internal_error"],
        Some(503) => &["service_unavailable"],
        _ => &[],
    };
    let known = message
        .get("error_type")
        .is_none_or(|kind| kind.as_str().is_some_and(|kind| expected.contains(&kind)));
    let worded = message.get("error").is_none_or(Value::is_string);
    Fault {
        code,
        again: !expected.is_empty() && known && worded,
        ..Fault::new("soniox_request_failed")
    }
}

fn same_origin(first: &Url, second: &Url) -> bool {
    first.origin() == second.origin()
        && first.scheme() == second.scheme()
        && second.username().is_empty()
        && second.password().is_none()
        && second.fragment().is_none_or(str::is_empty)
}

fn read<'a>(token: &Map<String, Value>, text: &'a str, hearing: Hearing) -> Token<'a> {
    let time = |key| {
        token
            .get(key)
            .and_then(Value::as_f64)
            .map(|time| time as u64)
    };
    let language = token.get("language").and_then(Value::as_str);
    let speaker = match token.get("speaker") {
        Some(Value::String(label)) => Some(label.trim().to_owned()),
        Some(Value::Number(number)) if !number.is_f64() => Some(number.to_string()),
        _ => None,
    }
    .filter(|label| !label.is_empty());
    Token {
        text,
        language: language
            .filter(|_| hearing.languages)
            .map(|language| language.trim().to_lowercase())
            .unwrap_or_default(),
        voice: match speaker {
            Some(label) => Voice::Known(label),
            None if token.contains_key("speaker") => Voice::Malformed,
            None => Voice::Missing,
        },
        start_ms: time("start_ms"),
        end_ms: time("end_ms"),
    }
}

pub(super) fn accepted(answer: &Frame) -> Result<(), Failure> {
    let unreadable = || failure::unverified(PROVIDER, FailureCategory::Provider);
    let answer = object(answer).ok_or_else(unreadable)?;
    if !failed(&answer) {
        return Ok(());
    }
    let fault = refusal(&answer);
    let mut failure = failure::failure(
        PROVIDER,
        "probe",
        fault.cause,
        fault.code.map_or(FailureCategory::Unknown, code_category),
    );
    if let Some(code) = fault.code {
        failure.status = http_status(code);
        failure = failure.with("provider_code", code);
    }
    Err(failure)
}
