use std::future::pending;
use std::sync::Arc;

use puripuly_base::speech::{Heard, Recognized, Recognizer, SegmentId};
use puripuly_base::{Channel, Clock, Time};
use puripuly_recognition::{self as recognition, Recognition, Service, Status, Stop};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::watch;

pub(crate) struct Recognizing {
    recognition: Recognition,
    recognized: UnboundedReceiver<Recognized>,
    chosen: u64,
    silenced: u64,
}

impl Recognizing {
    pub fn start(channel: Channel, clock: Clock) -> Self {
        let (recognition, recognized) = recognition::start(channel, clock);
        Self {
            recognition,
            recognized,
            chosen: 0,
            silenced: 0,
        }
    }

    pub fn serve(&mut self, recognizer: Recognizer, service: Arc<dyn Service>) {
        self.chosen = recognizer.revision;
        self.recognition.choose(Arc::new(recognizer), service);
        self.recognition.start();
    }

    pub fn stop(&mut self, stop: Stop) {
        if stop == Stop::Now {
            self.silenced = self.chosen;
        }
        self.recognition.stop(stop);
    }

    pub async fn next(&mut self) -> Recognized {
        while let Some(recognized) = self.recognized.recv().await {
            if !self.is_silenced(&recognized) {
                return recognized;
            }
        }
        pending().await
    }

    fn is_silenced(&self, recognized: &Recognized) -> bool {
        match recognized {
            Recognized::Began { recognizer, .. }
            | Recognized::Guess { recognizer, .. }
            | Recognized::Closed { recognizer, .. } => recognizer.revision <= self.silenced,
            _ => false,
        }
    }

    pub fn heard(&self, heard: Heard) {
        self.recognition.heard(heard);
    }

    pub fn early_useful(&self, early: bool) {
        self.recognition.early_useful(early);
    }

    pub fn holding(&self, segments: Vec<SegmentId>) {
        self.recognition.holding(segments);
    }

    pub fn fresh_since(&self, since: Option<Time>) {
        self.recognition.fresh_since(since);
    }

    pub fn watch(&self) -> watch::Receiver<Status> {
        self.recognition.watch()
    }

    pub async fn close(self) {
        self.recognition.close().await;
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use puripuly_base::speech::{Block, Boundary, Outcome, Position, SourceLanguage};
    use puripuly_recognition::stand_in::{StandIn, words};
    use puripuly_recognition::{Manners, Terms};
    use tokio::time::{sleep, timeout};

    use super::*;

    fn serve(recognizing: &mut Recognizing, revision: u64) {
        let recognizer = Recognizer {
            provider: "stand-in".into(),
            revision,
            source: SourceLanguage::Fixed("ko".into()),
        };
        let service =
            StandIn::answering("stand-in", Terms::default(), Manners::default(), |_, _| {
                Outcome::Final(words("heard"))
            });
        recognizing.serve(recognizer, service);
    }

    fn speak(recognizing: &Recognizing, number: u64) {
        let segment = SegmentId {
            channel: Channel::Own,
            number,
        };
        let block = |index: u64| Block {
            at: Position((number * 10 + index) * 512),
            heard: Clock::default().now(),
            samples: vec![0.1; 512].into(),
            likeness: 0.9,
            voiced: true,
        };
        recognizing.heard(Heard::Began {
            segment,
            onset: true,
            ends_after_ms: 700,
            from: block(0).at,
            lead: vec![block(0)],
        });
        recognizing.heard(Heard::Sound {
            segment: Some(segment),
            block: block(1),
        });
        recognizing.heard(Heard::Ended {
            segment,
            boundary: Boundary::Silence,
            silence_ms: 700,
            unfinished: false,
            at: block(2).heard,
        });
    }

    async fn closed(recognizing: &mut Recognizing) -> u64 {
        let closed = async {
            loop {
                if let Recognized::Closed { recognizer, .. } = recognizing.next().await {
                    return recognizer.revision;
                }
            }
        };
        timeout(Duration::from_secs(5), closed)
            .await
            .expect("no text came")
    }

    async fn with_text_waiting() -> Recognizing {
        let mut recognizing = Recognizing::start(Channel::Own, Clock::default());
        serve(&mut recognizing, 1);
        speak(&recognizing, 1);
        let mut waiting = 0;
        while waiting == 0 || waiting != recognizing.recognized.len() {
            waiting = recognizing.recognized.len();
            sleep(Duration::from_millis(50)).await;
        }
        recognizing
    }

    #[tokio::test]
    async fn text_that_comes_after_a_stop_is_dropped() {
        let mut recognizing = with_text_waiting().await;
        recognizing.stop(Stop::Now);
        serve(&mut recognizing, 2);
        speak(&recognizing, 2);
        assert_eq!(closed(&mut recognizing).await, 2);
    }

    #[tokio::test]
    async fn what_was_said_before_another_service_took_over_is_kept() {
        let mut recognizing = with_text_waiting().await;
        recognizing.stop(Stop::WhenFinished);
        serve(&mut recognizing, 2);
        assert_eq!(closed(&mut recognizing).await, 1);
    }
}
