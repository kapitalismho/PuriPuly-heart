use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use puripuly_base::speech::{Block, Outcome, Position, SegmentId, SpeakerRun, Transcript};
use puripuly_base::{Failure, FailureCategory, Time};
use puripuly_network::{Frame, SocketError, TransportError};
use puripuly_recognition::{Manners, News, Order, Refusal, Speech};
use serde_json::Value;

use crate::failure;
use crate::pcm::pcm16;
use crate::scribe::PROVIDER;
use crate::scribe::speakers::Speakers;
use crate::session::{Effect, Event, Machine as Driven, Mark, Outbox};
use crate::wire::WireEvent;

pub(crate) const START_MS: u64 = 10_000;
pub(crate) const SIGN_OF_LIFE_MS: u64 = 10_000;
pub(crate) const MOST_SAMPLES: usize = 30 * 16_000;
const LONGEST_TEXT: usize = 65_536;
const NORMAL: u16 = 1000;
const ERRORS: &[&str] = &[
    "auth_error",
    "chunk_size_exceeded",
    "error",
    "input_error",
    "insufficient_audio_activity",
    "invalid_request",
    "queue_overflow",
    "quota_exceeded",
    "rate_limited",
    "resource_exhausted",
    "server_error",
    "session_time_limit_exceeded",
    "transcriber_error",
];

#[derive(Clone, Debug)]
enum Life {
    Connecting,
    Starting { until: Time },
    Serving { said: Time },
    Leaving,
}

#[derive(Clone, Copy, Debug)]
struct Open {
    segment: SegmentId,
    committed: bool,
}

pub(crate) struct Machine {
    tells_speakers: bool,
    life: Life,
    speakers: Option<Speakers>,
    open: Option<Open>,
    samples: usize,
    index: u64,
    finishing: bool,
    outbox: Outbox,
}

impl Machine {
    pub(crate) fn new(tells_speakers: bool) -> Self {
        Self {
            tells_speakers,
            life: Life::Connecting,
            speakers: None,
            open: None,
            samples: 0,
            index: 0,
            finishing: false,
            outbox: Outbox::default(),
        }
    }

    fn ordered(&mut self, now: Time, order: Order, effects: &mut Vec<Effect>) {
        match order {
            Order::Begin { segment, .. } => {
                self.open = Some(Open {
                    segment,
                    committed: false,
                });
            }
            Order::Sound {
                segment: Some(segment),
                block,
            } if self.speaking() == Some(segment) => self.sound(now, segment, &block, effects),
            Order::End { segment, .. } if self.speaking() == Some(segment) => {
                self.commit(now, effects);
            }
            Order::Finish => {
                self.finishing = true;
                if self.speaking().is_some() {
                    self.commit(now, effects);
                }
                self.leave_when_done(effects);
            }
            Order::Close => self.leave(effects),
            Order::Wanted { .. }
            | Order::Sound { .. }
            | Order::Join { .. }
            | Order::End { .. }
            | Order::Interrupted(_) => {}
        }
    }

    fn speaking(&self) -> Option<SegmentId> {
        self.open
            .filter(|open| !open.committed)
            .map(|open| open.segment)
    }

    fn sound(&mut self, now: Time, segment: SegmentId, block: &Block, effects: &mut Vec<Effect>) {
        if self.samples + block.samples.len() > MOST_SAMPLES {
            return self.break_off("scribe_manual_commit_audio_limit", effects);
        }
        self.samples += block.samples.len();
        let mark = Mark {
            segment: Some(segment),
            up_to: Position(block.at.0 + block.samples.len() as u64),
        };
        self.say(now, &block.samples, Some(mark), effects);
    }

    fn commit(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if let Some(open) = &mut self.open {
            open.committed = true;
        }
        self.outbox.say(audio(&[], true), None, effects);
        self.life = Life::Serving { said: now };
    }

    fn say(&mut self, now: Time, samples: &[f32], mark: Option<Mark>, effects: &mut Vec<Effect>) {
        self.outbox.say(audio(samples, false), mark, effects);
        self.life = Life::Serving { said: now };
    }

    fn wired(&mut self, now: Time, event: WireEvent, effects: &mut Vec<Effect>) {
        match event {
            WireEvent::Opened => {
                self.life = Life::Starting {
                    until: now.after(START_MS),
                };
            }
            WireEvent::Refused(error) => self.unready(&error, effects),
            WireEvent::Heard(frame) => {
                let message = match &frame {
                    Frame::Text(text) => serde_json::from_str::<Value>(text),
                    Frame::Binary(bytes) => serde_json::from_slice(bytes),
                }
                .unwrap_or_default();
                match self.life {
                    Life::Serving { .. } => self.heard(&message, effects),
                    _ => self.started(now, &message, effects),
                }
            }
            WireEvent::Lost { writing, error } => match self.life {
                Life::Serving { .. } => self.broken(writing, &error, effects),
                _ => self.unready(&error, effects),
            },
            WireEvent::Said => self.outbox.said(effects),
            WireEvent::Gone => {}
        }
    }

    fn started(&mut self, now: Time, message: &Value, effects: &mut Vec<Effect>) {
        match read_start(message) {
            Ok(session) => {
                self.life = Life::Serving { said: now };
                self.speakers = self.tells_speakers.then(|| Speakers::new(&session));
                effects.push(Effect::News(News::Ready(Manners::default())));
            }
            Err(failure) => self.lose(*failure, false, effects),
        }
    }

    fn heard(&mut self, message: &Value, effects: &mut Vec<Effect>) {
        let speakers = &mut self.speakers;
        match message["message_type"].as_str().unwrap_or_default() {
            "partial_transcript" => {
                if let (Some(open), Some(text)) = (self.open, readable(&message["text"])) {
                    effects.push(Effect::News(News::Guess {
                        speech: Speech::Segment(open.segment),
                        transcript: Transcript {
                            text: text.into(),
                            ..Transcript::default()
                        },
                        settled: 0,
                        early: false,
                    }));
                }
            }
            "committed_transcript" => self.committed(message, effects),
            "diarized_transcript" => {
                let news = speakers.as_mut().and_then(|known| known.told(message));
                effects.extend(news.map(Effect::News));
            }
            "speakers_merged" => {
                let news = speakers.as_mut().map(|known| known.merge(message));
                effects.extend(news.into_iter().flatten().map(Effect::News));
            }
            "session_started" => self.break_off("scribe_duplicate_session_started", effects),
            error if ERRORS.contains(&error) => {
                effects.push(Effect::Note(format!("[STT] Scribe provider event {error}")));
                self.break_off(&format!("scribe_{error}"), effects);
            }
            _ => {}
        }
    }

    fn committed(&mut self, message: &Value, effects: &mut Vec<Effect>) {
        let index = &message["segment_index"];
        if self.speakers.is_some() || !index.is_null() {
            match index.as_u64() {
                None => return self.break_off("scribe_invalid_segment_index", effects),
                Some(index) if index < self.index => return,
                Some(index) if index > self.index => {
                    return self.break_off("scribe_skipped_segment_index", effects);
                }
                Some(_) => {}
            }
        }
        let Some(open) = self.open.filter(|open| open.committed) else {
            return self.break_off("scribe_unsolicited_committed_transcript", effects);
        };
        let Some(raw) = readable(&message["text"]) else {
            let cause = if message.get("text").is_none() {
                "scribe_committed_transcript_missing_text"
            } else {
                "scribe_invalid_committed_transcript"
            };
            return self.break_off(cause, effects);
        };
        let text = raw.trim();
        let outcome = if text.is_empty() {
            Outcome::Empty
        } else {
            let unknown = SpeakerRun {
                text: 0..text.len(),
                speaker: None,
                spoken_ms: None,
                overlaps: false,
            };
            let speakers = self.speakers.as_ref().map(|_| unknown);
            Outcome::Final(Transcript {
                text: text.into(),
                speakers: speakers.into_iter().collect(),
                ..Transcript::default()
            })
        };
        if let Some(speakers) = self.speakers.as_mut().filter(|_| !text.is_empty()) {
            speakers.remember(open.segment, self.index, raw.to_owned());
        }
        effects.push(Effect::News(News::Closed {
            speech: Speech::Segment(open.segment),
            outcome,
            joined: Vec::new(),
        }));
        self.open = None;
        self.samples = 0;
        self.index += 1;
        self.leave_when_done(effects);
    }

    fn unready(&mut self, error: &SocketError, effects: &mut Vec<Effect>) {
        let failure = failure::socket(PROVIDER, "readiness", "provider_not_ready", error);
        self.lose(failure, failure::passing(error), effects);
    }

    fn broken(&mut self, writing: bool, error: &SocketError, effects: &mut Vec<Effect>) {
        let (cause, again) = match error {
            SocketError::Closed(closed) => match closed.code {
                Some(1000 | 1001) => ("scribe_connection_closed", true),
                _ => ("scribe_connection_ended", true),
            },
            _ if !writing => ("scribe_connection_ended", true),
            error => {
                let cause = match self.open {
                    Some(Open {
                        committed: true, ..
                    }) => "scribe_commit_failed",
                    Some(_) => "scribe_write_failed",
                    None => "scribe_keepalive_failed",
                };
                (cause, failure::passing(error))
            }
        };
        let failure = failure::socket(PROVIDER, "receive", cause, error);
        self.lose(failure, again, effects);
    }

    fn break_off(&mut self, cause: &str, effects: &mut Vec<Effect>) {
        let again = matches!(
            cause,
            "scribe_manual_commit_audio_limit"
                | "scribe_session_time_limit_exceeded"
                | "scribe_insufficient_audio_activity"
                | "scribe_rate_limited"
                | "scribe_resource_exhausted"
                | "scribe_server_error"
        );
        self.lose(complaint("receive", cause), again, effects);
    }

    fn lose(&mut self, failure: Failure, again: bool, effects: &mut Vec<Effect>) {
        effects.push(Effect::News(News::Lost(Refusal {
            failure,
            again,
            rest: None,
        })));
        self.leave(effects);
    }

    fn leave_when_done(&mut self, effects: &mut Vec<Effect>) {
        if self.finishing && self.open.is_none() {
            self.leave(effects);
        }
    }

    fn leave(&mut self, effects: &mut Vec<Effect>) {
        if !matches!(self.life, Life::Leaving) {
            self.life = Life::Leaving;
            effects.push(Effect::Hang(NORMAL));
        }
    }
}

impl Driven for Machine {
    fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Wire(WireEvent::Gone) => effects.push(Effect::End),
            _ if matches!(self.life, Life::Leaving) => {}
            Event::Wire(event) => self.wired(now, event, &mut effects),
            Event::Order(order) => self.ordered(now, order, &mut effects),
            Event::Tick => match self.life {
                Life::Starting { until } if until <= now => {
                    let late = SocketError::Transport(TransportError::Timeout);
                    self.unready(&late, &mut effects);
                }
                Life::Serving { said } if now.since(said) >= SIGN_OF_LIFE_MS => {
                    self.say(now, &[], None, &mut effects);
                }
                _ => {}
            },
        }
        effects
    }

    fn wake(&self) -> Option<Time> {
        match self.life {
            Life::Starting { until } => Some(until),
            Life::Serving { said } => Some(said.after(SIGN_OF_LIFE_MS)),
            Life::Connecting | Life::Leaving => None,
        }
    }
}

pub(crate) fn read_start(message: &Value) -> Result<String, Box<Failure>> {
    let kind = message["message_type"].as_str().unwrap_or_default();
    let session = message["session_id"]
        .as_str()
        .filter(|session| !session.trim().is_empty() && session.chars().count() <= 256);
    match session {
        Some(session) if kind == "session_started" => Ok(session.to_owned()),
        _ if ERRORS.contains(&kind) => {
            Err(Box::new(complaint("readiness", &format!("scribe_{kind}"))))
        }
        _ => Err(Box::new(complaint(
            "readiness",
            "scribe_session_started_missing_id",
        ))),
    }
}

fn complaint(operation: &str, cause: &str) -> Failure {
    let category = match cause {
        "scribe_auth_error" => FailureCategory::Authentication,
        "scribe_quota_exceeded" => FailureCategory::Quota,
        "scribe_rate_limited" => FailureCategory::RateLimit,
        "scribe_committed_transcript_missing_text" => FailureCategory::Provider,
        _ => FailureCategory::Unknown,
    };
    failure::failure(PROVIDER, operation, cause, category)
}

fn readable(text: &Value) -> Option<&str> {
    text.as_str()
        .filter(|text| text.len() <= LONGEST_TEXT || text.chars().count() <= LONGEST_TEXT)
}

fn audio(samples: &[f32], commit: bool) -> Frame {
    let sound = BASE64_STANDARD.encode(pcm16(samples));
    Frame::Text(format!(
        r#"{{"message_type":"input_audio_chunk","audio_base_64":"{sound}","sample_rate":16000,"commit":{commit}}}"#
    ))
}
