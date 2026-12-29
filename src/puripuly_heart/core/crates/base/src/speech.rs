use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use crate::{Channel, Failure, Time};

pub const RATE: usize = 16_000;
pub const BLOCK: usize = 512;
pub const BLOCK_MS: u64 = 32;
pub const PEER_SHARING: &str = "peer_sharing";

pub const COHERE_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

pub fn cpu_provider(base: &str) -> Option<&'static str> {
    match base {
        "zh" => Some("local_fun_asr_nano"),
        "ja" => Some("local_kanaria_ja"),
        "ru" => Some("local_gigaam"),
        "id" | "ko" | "ms" | "th" | "vi" => Some("local_tinyasr"),
        _ if COHERE_LANGUAGES.contains(&base) => Some("local_cohere_nano"),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Position(pub u64);

#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub at: Position,
    pub heard: Time,
    pub samples: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Arrival {
    Sound(Piece),
    Interrupted(Interruption),
    Nothing,
    Ended(Option<Failure>),
}

pub trait SoundSource: Send + 'static {
    fn next(&mut self, within: Duration) -> Arrival;
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub at: Position,
    pub heard: Time,
    pub samples: Arc<[f32]>,
    pub likeness: f32,
    pub voiced: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SegmentId {
    pub channel: Channel,
    pub number: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Boundary {
    Silence,
    Pause,
    Deadline,
    Interrupted,
    SourceEnded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Interruption {
    Lost { samples: Option<u64> },
    Muted,
    HandedOver,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Heard {
    Began {
        segment: SegmentId,
        onset: bool,
        ends_after_ms: u64,
        from: Position,
        lead: Vec<Block>,
    },
    Sound {
        segment: Option<SegmentId>,
        block: Block,
    },
    Ended {
        segment: SegmentId,
        boundary: Boundary,
        silence_ms: u64,
        unfinished: bool,
        at: Time,
    },
    Interrupted(Interruption),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SourceLanguage {
    Fixed(Arc<str>),
    Detected { expected: Arc<[Arc<str>]> },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Recognizer {
    pub provider: Arc<str>,
    pub revision: u64,
    pub source: SourceLanguage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpeechId {
    Segment(SegmentId),
    Unit {
        channel: Channel,
        stream: u64,
        number: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Speaker {
    pub service: Arc<str>,
    pub scope: Arc<str>,
    pub label: Arc<str>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpeakerRun {
    pub text: Range<usize>,
    pub speaker: Option<Speaker>,
    pub spoken_ms: Option<Range<u64>>,
    pub overlaps: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LanguageRun {
    pub text: Range<usize>,
    pub language: Arc<str>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Transcript {
    pub text: Arc<str>,
    pub languages: Arc<[LanguageRun]>,
    pub speakers: Arc<[SpeakerRun]>,
    pub detected: Option<Arc<str>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Final(Transcript),
    Partial(Transcript, Failure),
    Empty,
    Suppressed,
    Failed(Failure),
    Expired,
    Cancelled,
    Streamed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpeakerChange {
    Revised {
        speech: SpeechId,
        speakers: Arc<[SpeakerRun]>,
    },
    Merged {
        from: Speaker,
        into: Speaker,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Server {
    pub service: Arc<str>,
    pub stream: Option<ServedStream>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ServedStream {
    pub from_number: u64,
    pub heard_from: Option<Time>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Recognized {
    Serving {
        channel: Channel,
        server: Option<Server>,
    },
    Interrupted {
        channel: Channel,
        at: Time,
    },
    Began {
        segment: SegmentId,
        heard_from: Time,
        at: Time,
        onset: bool,
        recognizer: Arc<Recognizer>,
    },
    Ended {
        segment: SegmentId,
        at: Time,
        boundary: Boundary,
        silence_ms: u64,
        unfinished: bool,
        length_ms: u64,
    },
    Guess {
        speech: SpeechId,
        recognizer: Arc<Recognizer>,
        transcript: Transcript,
        settled: usize,
        early: bool,
        at: Time,
    },
    Frozen {
        speech: SpeechId,
        at: Time,
    },
    Closed {
        speech: SpeechId,
        recognizer: Arc<Recognizer>,
        outcome: Outcome,
        joined: Vec<SegmentId>,
        voiced_to: Option<Time>,
        at: Time,
    },
    Speakers(SpeakerChange),
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Original {
    pub id: u64,
    pub speaker: u32,
    pub color: Option<u8>,
    pub run: Arc<str>,
    pub text: Arc<str>,
    pub spoken_to: Time,
    pub gap_ms: Option<u64>,
    pub at_pause: bool,
    pub estimated: bool,
}

impl fmt::Debug for Original {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Original")
            .field("id", &self.id)
            .field("speaker", &self.speaker)
            .finish_non_exhaustive()
    }
}
