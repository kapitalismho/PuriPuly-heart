use puripuly_base::speech::{
    Block, Boundary, Heard, Outcome, RATE, Recognized, SpeechId, Transcript,
};
use puripuly_base::{Channel, Failure, Time, Turn};
use puripuly_speech::{Cutting, Settings};
use serde_json::{Value, json};

use crate::lines::{say, say_at, told};

const PAUSE: u64 = RATE as u64 / 5;

pub fn name(channel: Channel) -> &'static str {
    match channel {
        Channel::Own => "self",
        Channel::Peer => "peer",
    }
}

pub fn rules(channel: Channel, rules: &Settings) {
    say(json!({
        "event": "rules",
        "channel": name(channel),
        "onset": rules.onset,
        "exit": rules.exit(),
        "hangover_ms": rules.hangover_ms,
        "pre_roll_ms": rules.pre_roll_ms,
        "deadlines": matches!(rules.cutting, Cutting::ForDelivery { .. }),
        "smart_turn": matches!(rules.cutting, Cutting::ForDelivery { smart_turn: true, .. }),
    }));
}

pub fn turn(turn: &Turn) {
    say(json!({
        "event": "turn",
        "channel": name(turn.channel),
        "turn": turn.id.0,
        "text": turn.source.text,
    }));
}

#[derive(Default)]
pub struct Shown {
    end: u64,
    quiet: Option<u64>,
}

impl Shown {
    pub fn hear(&mut self, heard: &Heard) {
        match heard {
            Heard::Began {
                segment,
                onset,
                from,
                lead,
                ..
            } => {
                let start = lead.first().map_or(from.0, |block| block.at.0);
                self.quiet = None;
                self.end = lead.last().map_or(from.0, end);
                say(json!({
                    "event": "began",
                    "channel": name(segment.channel),
                    "segment": segment.number,
                    "start": seconds(start),
                    "onset": onset,
                }));
            }
            Heard::Sound {
                segment: Some(segment),
                block,
            } => {
                self.end = end(block);
                if !block.voiced {
                    self.quiet.get_or_insert(block.at.0);
                } else if let Some(quiet) = self.quiet.take()
                    && block.at.0 - quiet >= PAUSE
                {
                    say(json!({
                        "event": "resumed",
                        "channel": name(segment.channel),
                        "segment": segment.number,
                        "start": seconds(block.at.0),
                        "after_ms": (block.at.0 - quiet) * 1_000 / RATE as u64,
                    }));
                }
            }
            Heard::Ended {
                segment,
                boundary,
                silence_ms,
                unfinished,
                ..
            } => say(json!({
                "event": "ended",
                "channel": name(segment.channel),
                "segment": segment.number,
                "end": seconds(self.end),
                "reason": match boundary {
                    Boundary::Silence => "silence",
                    Boundary::Pause => "pause",
                    Boundary::Deadline => "deadline",
                    Boundary::Interrupted => "interrupted",
                    Boundary::SourceEnded => "source_ended",
                },
                "silence_ms": silence_ms,
                "unfinished": unfinished,
            })),
            Heard::Sound { segment: None, .. } | Heard::Interrupted(_) => {}
        }
    }
}

fn end(block: &Block) -> u64 {
    block.at.0 + block.samples.len() as u64
}

pub fn seconds(samples: u64) -> f64 {
    samples as f64 / RATE as f64
}

pub fn tell(recognized: &Recognized) {
    match recognized {
        Recognized::Guess {
            speech,
            transcript,
            early,
            at,
            ..
        } => line(
            *at,
            *speech,
            json!({"event": "guess", "text": transcript.text, "early": early}),
        ),
        Recognized::Closed {
            speech,
            outcome,
            joined,
            at,
            ..
        } => {
            let mut closed = described(outcome);
            closed["joined"] = joined.iter().map(|segment| segment.number).collect();
            line(*at, *speech, closed);
        }
        Recognized::Serving { .. }
        | Recognized::Interrupted { .. }
        | Recognized::Began { .. }
        | Recognized::Ended { .. }
        | Recognized::Frozen { .. }
        | Recognized::Speakers(_) => {}
    }
}

fn line(at: Time, speech: SpeechId, mut line: Value) {
    match speech {
        SpeechId::Segment(segment) => {
            line["channel"] = name(segment.channel).into();
            line["segment"] = segment.number.into();
        }
        SpeechId::Unit {
            channel,
            stream,
            number,
        } => {
            line["channel"] = name(channel).into();
            line["stream"] = stream.into();
            line["unit"] = number.into();
        }
    }
    say_at(at, line);
}

fn described(outcome: &Outcome) -> Value {
    let closed = |name: &str, transcript: Option<&Transcript>, failure: Option<&Failure>| {
        json!({
            "event": "closed",
            "outcome": name,
            "text": transcript.map_or("", |transcript| &*transcript.text),
            "language": transcript.and_then(|transcript| transcript.detected.clone()),
            "failure": failure.map(told),
        })
    };
    match outcome {
        Outcome::Final(transcript) => closed("final", Some(transcript), None),
        Outcome::Partial(transcript, failure) => closed("partial", Some(transcript), Some(failure)),
        Outcome::Empty => closed("empty", None, None),
        Outcome::Suppressed => closed("suppressed", None, None),
        Outcome::Failed(failure) => closed("failed", None, Some(failure)),
        Outcome::Expired => closed("expired", None, None),
        Outcome::Cancelled => closed("cancelled", None, None),
        Outcome::Streamed => closed("streamed", None, None),
    }
}
