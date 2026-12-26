use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use puripuly_base::speech::{
    Block, Boundary, Heard, Outcome, Position, Recognized, Recognizer, SegmentId, SourceLanguage,
    SpeechId,
};
use puripuly_base::{Channel, Clock, Failure, FailureCategory};
use puripuly_recognition::stand_in::{Opened, StandIn, words};
use puripuly_recognition::{
    Manners, News, Order, Phase, Recognition, Refusal, Speech, Stop, Terms, start,
};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

const SECRET: &str = "words nobody may log";
static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Lines;

impl log::Log for Lines {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        LINES.lock().unwrap().push(record.args().to_string());
    }

    fn flush(&self) {}
}

fn recognizer() -> Arc<Recognizer> {
    Arc::new(Recognizer {
        provider: "stand-in".into(),
        revision: 1,
        source: SourceLanguage::Fixed("ko".into()),
    })
}

struct Ear {
    clock: Clock,
    position: u64,
    segments: u64,
}

impl Ear {
    fn block(&mut self, segment: Option<SegmentId>, recognition: &Recognition) -> Block {
        let block = Block {
            at: Position(self.position),
            heard: self.clock.now(),
            samples: vec![0.1; 512].into(),
            likeness: 0.9,
            voiced: segment.is_some(),
        };
        self.position += 512;
        recognition.heard(Heard::Sound {
            segment,
            block: block.clone(),
        });
        block
    }

    async fn speak(&mut self, blocks: usize, recognition: &Recognition) {
        let lead = self.block(None, recognition);
        self.segments += 1;
        let segment = SegmentId {
            channel: Channel::Own,
            number: self.segments,
        };
        recognition.heard(Heard::Began {
            segment,
            onset: true,
            ends_after_ms: 700,
            from: lead.at,
            lead: vec![lead],
        });
        for _ in 0..blocks {
            tokio::time::sleep(Duration::from_millis(1)).await;
            self.block(Some(segment), recognition);
        }
        recognition.heard(Heard::Ended {
            segment,
            boundary: Boundary::Silence,
            silence_ms: 700,
            unfinished: false,
            at: self.clock.now(),
        });
    }
}

async fn closed(recognized: &mut UnboundedReceiver<Recognized>) -> (u64, Outcome) {
    loop {
        let next = timeout(Duration::from_secs(5), recognized.recv()).await;
        if let Recognized::Closed {
            speech: SpeechId::Segment(segment),
            outcome,
            ..
        } = next.expect("no result").expect("no task")
        {
            return (segment.number, outcome);
        }
    }
}

async fn hears(session: &mut Opened, segment: u64) -> Vec<u64> {
    let mut heard = Vec::new();
    loop {
        match session.orders.recv().await.expect("dropped") {
            Order::Sound {
                segment: Some(of),
                block,
            } if of.number == segment => heard.push(block.at.0 / 512),
            Order::End { segment: of, .. } if of.number == segment => return heard,
            _ => {}
        }
    }
}

#[tokio::test]
async fn a_lost_connection_is_replaced_and_every_segment_gets_its_result() {
    let _ = log::set_logger(&Lines);
    log::set_max_level(log::LevelFilter::Trace);
    let clock = Clock::default();
    let (service, mut opened) = StandIn::by_hand("stand-in", Terms::default());
    let (recognition, mut recognized) = start(Channel::Own, clock);
    recognition.choose(recognizer(), service.clone());
    recognition.start();
    let mut ear = Ear {
        clock,
        position: 0,
        segments: 0,
    };
    ear.speak(20, &recognition).await;
    let first = opened.recv().await.unwrap();
    let _ = first.news.send(News::Lost(Refusal {
        failure: Failure::new("test", "connect", "stt.gone", FailureCategory::Connectivity),
        again: true,
        rest: None,
    }));
    let lost = Instant::now();
    drop(first);
    ear.speak(20, &recognition).await;
    let mut second = opened.recv().await.unwrap();
    assert!(lost.elapsed() >= Duration::from_millis(790));
    let _ = second.news.send(News::Ready(Manners::default()));
    for (number, positions) in [(1, 0..21), (2, 21..42)] {
        assert_eq!(hears(&mut second, number).await, Vec::from_iter(positions));
        let segment = SegmentId {
            channel: Channel::Own,
            number,
        };
        let _ = second.news.send(News::Closed {
            speech: Speech::Segment(segment),
            outcome: Outcome::Final(words(SECRET)),
            joined: Vec::new(),
        });
        let (closed, outcome) = closed(&mut recognized).await;
        assert_eq!((closed, outcome), (number, Outcome::Final(words(SECRET))));
    }
    recognition.stop(Stop::WhenFinished);
    let mut status = recognition.watch();
    status
        .wait_for(|status| status.phase == Phase::Stopping)
        .await
        .unwrap();
    while second.orders.recv().await != Some(Order::Finish) {}
    drop(second);
    status
        .wait_for(|status| status.phase == Phase::Off)
        .await
        .unwrap();
    assert_eq!(service.left(), [(Channel::Own, true)]);
    recognition.close().await;
    while let Some(last) = recognized.recv().await {
        assert!(matches!(last, Recognized::Serving { server: None, .. }));
    }

    let lines = LINES.lock().unwrap();
    assert!(!lines.iter().any(|line| line.contains(SECRET)));
    for name in [
        "attempt_failed",
        "stream_resumed",
        "terminal",
        "session_retired",
    ] {
        assert!(lines.iter().any(|line| line.contains(name)), "{name}");
    }
    for line in lines.iter() {
        println!("{line}");
    }
}

#[tokio::test]
async fn dropping_the_handle_closes_the_session_and_ends_the_task() {
    let clock = Clock::default();
    let (service, mut opened) = StandIn::by_hand("stand-in", Terms::default());
    let (recognition, mut recognized) = start(Channel::Own, clock);
    recognition.choose(recognizer(), service.clone());
    recognition.start();
    let mut ear = Ear {
        clock,
        position: 0,
        segments: 0,
    };
    ear.speak(3, &recognition).await;
    let mut session = opened.recv().await.unwrap();
    drop(recognition);
    while session.orders.recv().await != Some(Order::Close) {}
    assert_eq!(closed(&mut recognized).await, (1, Outcome::Cancelled));
    assert!(service.left().is_empty());
    drop(session);
    assert!(recognized.recv().await.is_none());
    assert_eq!(service.left(), [(Channel::Own, false)]);
}
