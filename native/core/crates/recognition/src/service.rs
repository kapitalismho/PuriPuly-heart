use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{
    Block, Boundary, Interruption, Outcome, Position, Recognizer, SegmentId, SpeakerChange,
    SpeechId, Transcript,
};
use puripuly_base::{Channel, Clock, Failure};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

pub type Opening<'a> = Pin<Box<dyn Future<Output = Result<Session, Refusal>> + Send + 'a>>;
pub type Closing<'a> = Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Manners {
    pub continuous: bool,
    pub overlapping: bool,
    pub longest_session: Option<Duration>,
    pub closes_when_idle: Option<Duration>,
    pub final_within: Duration,
}

impl Default for Manners {
    fn default() -> Self {
        Self {
            continuous: false,
            overlapping: false,
            longest_session: Some(Duration::from_secs(59 * 60)),
            closes_when_idle: Some(Duration::from_secs(60)),
            final_within: Duration::from_secs(10),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub failure: Failure,
    pub again: bool,
}

pub trait Service: Send + Sync + 'static {
    fn provider(&self) -> &str;

    fn manners(&self) -> Manners;

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, clock: Clock) -> Opening<'_>;

    fn close(&self) -> Closing<'_>;
}

pub struct Session {
    pub orders: UnboundedSender<Order>,
    pub news: UnboundedReceiver<News>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Order {
    Begin {
        segment: SegmentId,
    },
    Sound {
        segment: Option<SegmentId>,
        block: Block,
    },
    End {
        segment: SegmentId,
        boundary: Boundary,
        silence_ms: u64,
    },
    Join {
        segment: SegmentId,
        earlier: Vec<SegmentId>,
    },
    Abandon {
        segment: SegmentId,
    },
    Interrupted(Interruption),
    Close,
}

#[derive(Clone, Debug, PartialEq)]
pub enum News {
    Sent {
        up_to: Position,
    },
    Guess {
        speech: SpeechId,
        transcript: Transcript,
        settled: usize,
        early: bool,
    },
    Closed {
        speech: SpeechId,
        outcome: Outcome,
        joined: Vec<SegmentId>,
    },
    Speakers(SpeakerChange),
    Retiring,
    Released(Option<Refusal>),
}
