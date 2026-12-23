use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use puripuly_base::speech::Outcome;
use puripuly_base::speech::{
    Arrival, Heard, Piece, Position, Recognizer, SegmentId, SoundSource, SourceLanguage,
};
use puripuly_base::{Channel, Clock};
use puripuly_recognition::stand_in::{Opened, StandIn, words};
use puripuly_recognition::{Manners, News, Order, Recognition, Speech, Stop, Terms, start};
use puripuly_speech::{Cutting, Mute, Numbers, Runtime, Settings, Setup, Silero, Timeline, listen};

const CONNECTS_AFTER: Duration = Duration::from_millis(700);
const ANSWERS_AFTER: Duration = Duration::from_millis(400);
const PIECE: usize = 160;
const SENTENCES: usize = 3;

type Seen = Arc<Mutex<BTreeSet<Position>>>;

static RUNTIME: LazyLock<Runtime> = LazyLock::new(|| {
    let library = std::env::var_os("PURIPULY_ONNXRUNTIME").map_or_else(
        || repository().join(".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
        PathBuf::from,
    );
    Runtime::load(&library).unwrap()
});

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..")
}

struct Played {
    samples: Vec<f32>,
    at: usize,
    starts_at: u64,
    clock: Clock,
}

impl Played {
    fn new(sentences: usize, starts_at: u64, clock: Clock) -> Self {
        let path = repository().join("protocol/values/speech/sentence-en.wav");
        let sentence: Vec<_> = hound::WavReader::open(path)
            .unwrap()
            .samples::<i16>()
            .map(|sample| f32::from(sample.unwrap()) / 32768.0)
            .chain([0.0; 24_000])
            .collect();
        Self {
            samples: sentence.repeat(sentences),
            at: 0,
            starts_at,
            clock,
        }
    }
}

impl SoundSource for Played {
    fn next(&mut self, _: Duration) -> Arrival {
        if self.at >= self.samples.len() {
            return Arrival::Ended(None);
        }
        let end = self.samples.len().min(self.at + PIECE);
        let samples = self.samples[self.at..end].to_vec();
        let at = Position(self.starts_at + self.at as u64);
        self.at = end;
        Arrival::Sound(Piece {
            at,
            heard: self.clock.now(),
            samples,
        })
    }
}

struct Channels {
    clock: Clock,
    recognition: Recognition,
    timeline: Timeline,
    numbers: Numbers,
    spoken: BTreeSet<Position>,
    taken: Seen,
}

impl Channels {
    fn new() -> Self {
        let clock = Clock::default();
        let (recognition, _recognized) = start(Channel::Peer, clock);
        Self {
            clock,
            recognition,
            timeline: Timeline::default(),
            numbers: Numbers::default(),
            spoken: BTreeSet::new(),
            taken: Seen::default(),
        }
    }

    fn serve(&self, revision: u64, continuous: bool) {
        let (service, mut opened) = StandIn::by_hand("stand-in", Terms::default());
        let taken = self.taken.clone();
        tokio::spawn(async move {
            while let Some(session) = opened.recv().await {
                tokio::spawn(answer(session, continuous, taken.clone()));
            }
        });
        let recognizer = Recognizer {
            provider: "stand-in".into(),
            revision,
            source: SourceLanguage::Fixed("en".into()),
        };
        self.recognition.choose(Arc::new(recognizer), service);
    }

    async fn hear(&mut self, sentences: usize, starts_at: u64) {
        let model = repository().join("src/puripuly_heart/data/vad/silero_vad.onnx");
        let (_ear, mut heard) = listen(Setup {
            channel: Channel::Peer,
            source: Box::new(Played::new(sentences, starts_at, self.clock)),
            settings: Settings {
                cutting: Cutting::AtSilence,
                ..Settings::PEER
            },
            mute: Mute::Open,
            silero: Silero::load(&RUNTIME, &model, Channel::Peer).unwrap(),
            smart_turn: None,
            numbers: self.numbers.clone(),
            timeline: self.timeline.clone(),
            clock: self.clock,
        })
        .unwrap();
        let mut last = self.spoken.last().copied();
        while let Some(event) = heard.recv().await {
            if let Heard::Sound { segment, block } = &event {
                assert!(last.is_none_or(|last| last < block.at), "time went back");
                last = Some(block.at);
                if segment.is_some() {
                    self.spoken.insert(block.at);
                }
            }
            self.recognition.heard(event);
        }
    }

    async fn everything_arrives(&self) {
        let arrived = async {
            while !self.spoken.is_subset(&self.taken.lock().unwrap()) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let complete = tokio::time::timeout(Duration::from_secs(10), arrived).await;
        let missing = self.spoken.difference(&self.taken.lock().unwrap()).count();
        assert!(complete.is_ok(), "{missing} blocks of speech were dropped");
    }
}

async fn answer(mut session: Opened, continuous: bool, taken: Seen) {
    tokio::time::sleep(CONNECTS_AFTER).await;
    let manners = Manners {
        continuous,
        ..Manners::default()
    };
    let _ = session.news.send(News::Ready(manners));
    let mut units = 0;
    while let Some(order) = session.orders.recv().await {
        let news = match order {
            Order::Sound { segment, block } => {
                taken.lock().unwrap().insert(block.at);
                News::Sent {
                    segment: segment.filter(|_: &SegmentId| !continuous),
                    up_to: Position(block.at.0 + block.samples.len() as u64),
                }
            }
            Order::End { segment, .. } => {
                tokio::time::sleep(ANSWERS_AFTER).await;
                units += 1;
                News::Closed {
                    speech: if continuous {
                        Speech::Unit(units)
                    } else {
                        Speech::Segment(segment)
                    },
                    outcome: Outcome::Final(words("heard")),
                    joined: Vec::new(),
                }
            }
            Order::Finish | Order::Close => return,
            _ => continue,
        };
        let _ = session.news.send(news);
    }
}

async fn twice(first: bool, second: Option<bool>, starts_at: u64) {
    let mut channel = Channels::new();
    channel.serve(1, first);
    channel.recognition.start();
    channel.hear(SENTENCES, 0).await;
    channel.everything_arrives().await;
    channel.recognition.stop(Stop::WhenFinished);
    if let Some(second) = second {
        channel.serve(2, second);
    }
    channel.recognition.start();
    channel.hear(SENTENCES, starts_at).await;
    channel.everything_arrives().await;
}

#[tokio::test]
async fn a_second_run_with_another_service_loses_nothing() {
    twice(true, Some(false), 0).await;
    twice(false, Some(true), 0).await;
}

#[tokio::test]
async fn a_second_run_with_the_same_service_loses_nothing() {
    twice(true, None, 0).await;
    twice(false, None, 0).await;
}

#[tokio::test]
async fn a_shared_microphone_that_runs_already_loses_nothing() {
    twice(true, Some(false), 16_128).await;
    twice(true, None, 48_256).await;
}

#[tokio::test]
async fn another_source_while_recognition_goes_on_loses_nothing() {
    for continuous in [true, false] {
        let mut channel = Channels::new();
        channel.serve(1, continuous);
        channel.recognition.start();
        channel.hear(SENTENCES, 0).await;
        channel.everything_arrives().await;
        channel.hear(1, 0).await;
        channel.everything_arrives().await;
    }
}
