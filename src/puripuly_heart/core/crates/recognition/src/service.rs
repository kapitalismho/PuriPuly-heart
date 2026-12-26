use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{
    Block, Boundary, Interruption, Outcome, Position, Recognizer, SegmentId, Speaker, SpeakerRun,
    Transcript,
};
use puripuly_base::{Channel, Clock, Failure, Time};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Terms {
    pub ready_within: Option<Duration>,
    pub opens_at_start: bool,
    pub overlapping: bool,
}

impl Default for Terms {
    fn default() -> Self {
        Self {
            ready_within: Some(Duration::from_secs(30)),
            opens_at_start: false,
            overlapping: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manners {
    pub member: Option<Arc<str>>,
    pub continuous: bool,
    pub at_once: usize,
    pub longest_session: Option<Duration>,
    pub closes_when_idle: Option<Duration>,
    pub final_within: Duration,
}

impl Default for Manners {
    fn default() -> Self {
        Self {
            member: None,
            continuous: false,
            at_once: 1,
            longest_session: Some(Duration::from_secs(59 * 60)),
            closes_when_idle: Some(Duration::from_secs(60)),
            final_within: Duration::from_secs(12),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub failure: Failure,
    pub again: bool,
    pub rest: Option<Duration>,
}

pub trait Service: Send + Sync + 'static {
    fn provider(&self) -> &str;

    fn terms(&self, channel: Channel) -> Terms;

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, clock: Clock) -> Session;

    fn open_command(
        &self,
        channel: Channel,
        recognizer: Arc<Recognizer>,
        clock: Clock,
        _words: Arc<[String]>,
    ) -> Session {
        self.open(channel, recognizer, clock)
    }

    fn left(&self, _channel: Channel, _returning: bool) {}
}

pub struct Session {
    pub orders: UnboundedSender<Order>,
    pub news: UnboundedReceiver<News>,
}

impl Session {
    pub fn start<Run, Running>(run: Run) -> Self
    where
        Run: FnOnce(UnboundedReceiver<Order>, UnboundedSender<News>) -> Running,
        Running: Future<Output = ()> + Send + 'static,
    {
        let (orders, received) = unbounded_channel();
        let (sent, news) = unbounded_channel();
        let running = run(received, sent.clone());
        tokio::spawn(async move {
            running.await;
            let _ = sent.send(News::Released);
        });
        Self { orders, news }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Order {
    Wanted {
        early: bool,
    },
    Begin {
        segment: SegmentId,
        from: Position,
        ends_after_ms: u64,
    },
    Sound {
        segment: Option<SegmentId>,
        block: Block,
    },
    Join {
        segment: SegmentId,
        earlier: Vec<SegmentId>,
    },
    End {
        segment: SegmentId,
        boundary: Boundary,
        silence_ms: u64,
        length_ms: u64,
        expires: Time,
    },
    Interrupted(Interruption),
    Finish,
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Speech {
    Segment(SegmentId),
    Unit(u64),
}

#[derive(Clone, Debug, PartialEq)]
pub enum News {
    Ready(Manners),
    Sent {
        segment: Option<SegmentId>,
        up_to: Position,
    },
    Guess {
        speech: Speech,
        transcript: Transcript,
        settled: usize,
        early: bool,
    },
    Frozen {
        unit: u64,
    },
    Closed {
        speech: Speech,
        outcome: Outcome,
        joined: Vec<SegmentId>,
    },
    SpeakersRevised {
        segment: SegmentId,
        speakers: Arc<[SpeakerRun]>,
    },
    SpeakersMerged {
        from: Speaker,
        into: Speaker,
    },
    Retiring,
    Lost(Refusal),
    Released,
}
