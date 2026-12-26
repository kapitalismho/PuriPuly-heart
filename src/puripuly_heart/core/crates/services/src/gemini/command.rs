use std::time::Duration;

use puripuly_base::speech::{Outcome, Position, SegmentId, Transcript};
use puripuly_base::{Failure, FailureCategory, Time};
use puripuly_network::{Frame, SocketError, TransportError};
use puripuly_recognition::{Manners, News, Order, Speech};
use serde_json::{Value, json};

use super::live::{self, Trouble};
use super::transcribe::{
    HEARING, LONGEST_MS, OPENING, PROVIDER, WRITING, after_leading_punctuation, refusal,
};
use crate::session::{Effect, Event, Machine, Mark, Outbox};
use crate::wire::WireEvent;

const FINAL_WITHIN: Duration = Duration::from_secs(2);

const AMBIGUOUS: Trouble = Trouble {
    provider: PROVIDER,
    operation: "receive",
    cause: "gemini_ambiguous_command_transcription",
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Opening { until: Time },
    Open,
    Leaving,
}

#[derive(Clone)]
pub(super) struct Command {
    setup: Option<Value>,
    stage: Stage,
    outbox: Outbox,
    writing: usize,
    before_end: Option<usize>,
    segment: Option<SegmentId>,
    heard_early: bool,
    finishing: bool,
}

pub(super) fn by_hand(mut setup: Value) -> Value {
    setup["setup"]["realtimeInputConfig"]["automatic_activity_detection"] =
        json!({ "disabled": true });
    setup
}

impl Command {
    pub(super) fn new(now: Time, setup: Value) -> Self {
        Self {
            setup: Some(setup),
            stage: Stage::Opening {
                until: now.after(live::OPENS_WITHIN.as_millis() as u64),
            },
            outbox: Outbox::default(),
            writing: 0,
            before_end: None,
            segment: None,
            heard_early: false,
            finishing: false,
        }
    }

    fn order(&mut self, order: Order, effects: &mut Vec<Effect>) {
        match order {
            Order::Begin { segment, .. } => {
                self.segment = Some(segment);
                self.before_end = None;
                self.heard_early = false;
                self.say(live::activity_start(), None, effects);
            }
            Order::Sound {
                segment: segment @ Some(_),
                block,
            } => {
                let up_to = Position(block.at.0 + block.samples.len() as u64);
                let sound = live::sound([&*block.samples]);
                self.say(sound, Some(Mark { segment, up_to }), effects);
            }
            Order::End { .. } => {
                self.before_end = Some(self.writing);
                self.say(live::activity_end(), None, effects);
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

    fn say(&mut self, frame: Frame, mark: Option<Mark>, effects: &mut Vec<Effect>) {
        self.writing += 1;
        self.outbox.say(frame, mark, effects);
    }

    fn finish(&mut self, effects: &mut Vec<Effect>) {
        if self.finishing && self.segment.is_none() {
            self.leave(effects);
        }
    }

    fn leave(&mut self, effects: &mut Vec<Effect>) {
        self.stage = Stage::Leaving;
        effects.push(Effect::Hang(live::NORMAL));
    }

    fn lose(&mut self, failure: Failure, effects: &mut Vec<Effect>) {
        effects.push(Effect::News(News::Lost(refusal(failure))));
        self.leave(effects);
    }

    fn close(&mut self, outcome: Outcome, effects: &mut Vec<Effect>) {
        if let Some(segment) = self.segment.take() {
            effects.push(Effect::News(News::Closed {
                speech: Speech::Segment(segment),
                outcome,
                joined: Vec::new(),
            }));
        }
        self.finish(effects);
    }

    fn wire(&mut self, event: WireEvent, effects: &mut Vec<Effect>) {
        let opening = matches!(self.stage, Stage::Opening { .. });
        match event {
            WireEvent::Gone => effects.push(Effect::End),
            _ if self.stage == Stage::Leaving => {}
            WireEvent::Opened => {
                if let Some(setup) = self.setup.take() {
                    self.say(Frame::Text(setup.to_string()), None, effects);
                }
            }
            WireEvent::Said => {
                self.outbox.said(effects);
                self.writing -= 1;
                if let Some(before) = &mut self.before_end {
                    *before = before.saturating_sub(1);
                }
            }
            WireEvent::Heard(frame) => self.heard(&frame, effects),
            WireEvent::Refused(error) => self.lose(OPENING.socket(&error), effects),
            WireEvent::Lost { error, .. } if opening => {
                self.lose(OPENING.socket(&error), effects);
            }
            WireEvent::Lost { writing, error } => {
                let trouble = if writing { WRITING } else { HEARING };
                self.lose(trouble.socket(&error), effects);
            }
        }
    }

    fn heard(&mut self, frame: &Frame, effects: &mut Vec<Effect>) {
        let opening = matches!(self.stage, Stage::Opening { .. });
        let trouble = if opening { OPENING } else { HEARING };
        let Ok(message) = live::read(frame) else {
            return self.lose(trouble.failure(FailureCategory::Provider), effects);
        };
        if let Some(complaint) = &message.error {
            return self.lose(trouble.complaint(complaint), effects);
        }
        if opening {
            self.stage = Stage::Open;
            effects.push(Effect::News(News::Ready(Manners {
                longest_session: Some(Duration::from_millis(LONGEST_MS)),
                final_within: FINAL_WITHIN,
                ..Manners::default()
            })));
        }
        let content = message.server_content.unwrap_or_default();
        if let Some(said) = content.input_transcription
            && said.finished != Some(false)
        {
            self.transcribed(&said.text.unwrap_or_default(), effects);
        }
    }

    fn transcribed(&mut self, text: &str, effects: &mut Vec<Effect>) {
        if self.before_end != Some(0) {
            self.heard_early |= self.segment.is_some();
            return;
        }
        let text = after_leading_punctuation(text).trim();
        let outcome = if self.heard_early {
            Outcome::Failed(AMBIGUOUS.failure(FailureCategory::Provider))
        } else if text.is_empty() {
            Outcome::Empty
        } else {
            Outcome::Final(Transcript {
                text: text.into(),
                ..Transcript::default()
            })
        };
        self.close(outcome, effects);
    }
}

impl Machine for Command {
    fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Wire(event) => self.wire(event, &mut effects),
            _ if self.stage == Stage::Leaving => {}
            Event::Order(order) => self.order(order, &mut effects),
            Event::Tick => {
                if matches!(self.stage, Stage::Opening { until } if until <= now) {
                    let error = SocketError::Transport(TransportError::Timeout);
                    self.lose(OPENING.socket(&error), &mut effects);
                }
            }
        }
        effects
    }

    fn wake(&self) -> Option<Time> {
        match self.stage {
            Stage::Opening { until } => Some(until),
            Stage::Open | Stage::Leaving => None,
        }
    }
}
