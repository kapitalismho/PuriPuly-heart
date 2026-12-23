use std::sync::Arc;
use std::time::Duration;

use puripuly_audio::loopback::Captured;
use puripuly_audio::microphone::{Microphone, Purpose};
use puripuly_base::{Channel, Clock, Failure, FailureCategory};
use puripuly_speech::{Cutting, Level, Mute, Presence, Settings, Setup, Timeline, listen};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::watch;
use tokio::time::sleep;

use crate::News;
use crate::owner::changed;
use crate::plan::Source;
use crate::sound::Ears;
use crate::state::Reading;

const PAUSE: Duration = Duration::from_secs(2);

pub(crate) struct Meter {
    pub channel: Channel,
    pub source: Source,
    pub settings: Settings,
    pub ears: Ears,
    pub microphone: Microphone,
    pub clock: Clock,
    pub news: UnboundedSender<News>,
}

pub(crate) fn reading(level: Level) -> Reading {
    Reading {
        level: f64::from(level.peak.min(1.0)),
        probability: f64::from(level.likeness),
        threshold: level.threshold,
        speech: f64::from(level.likeness) >= level.threshold,
        failure: None,
    }
}

impl Meter {
    pub async fn run(self) {
        let mut told = None;
        loop {
            let failure = self.measure().await;
            if told.as_ref() != Some(&failure.code) {
                log::info!(
                    "[Capture] level_measurement channel={} code={}",
                    self.name(),
                    failure.code
                );
                told = Some(failure.code.clone());
            }
            self.tell(Reading {
                threshold: self.settings.onset,
                failure: Some(failure),
                ..Reading::default()
            });
            sleep(PAUSE).await;
        }
    }

    async fn measure(&self) -> Arc<Failure> {
        let (source, microphone) = (self.source.clone(), self.microphone.clone());
        let opening = self
            .ears
            .clone()
            .open(self.channel, source, microphone, Purpose::Level);
        let mut opened = match opening.await {
            Ok(opened) => opened,
            Err(failure) => return failure,
        };
        self.tell_captured(opened.captured.as_mut());
        self.tell(Reading {
            threshold: self.settings.onset,
            ..Reading::default()
        });
        let ear = listen(Setup {
            channel: self.channel,
            source: opened.source,
            settings: Settings {
                cutting: Cutting::Never,
                ..self.settings
            },
            mute: Mute::Open,
            silero: opened.silero,
            smart_turn: None,
            numbers: self.ears.numbers.clone(),
            timeline: Timeline::default(),
            clock: self.clock,
        });
        let (ear, mut heard) = match ear {
            Ok(ear) => ear,
            Err(error) => {
                let code = format!("capture.{}.source_open_failed", self.name());
                let failure = Failure::new("capture", "level", &code, FailureCategory::Internal);
                return Arc::new(failure.with("detail", error.to_string()));
            }
        };
        let mut level = ear.level();
        loop {
            tokio::select! {
                sound = heard.recv() => if sound.is_none() {
                    break;
                },
                Ok(()) = level.changed() => {
                    let level = *level.borrow_and_update();
                    self.tell(reading(level));
                }
                () = changed(opened.captured.as_mut()) => {
                    self.tell_captured(opened.captured.as_mut());
                }
            }
        }
        let ended = match &ear.state().borrow().presence {
            Presence::Ended(Some(failure)) => failure.clone(),
            _ => Failure::new(
                "capture",
                "level",
                "no_audio_frames",
                FailureCategory::Unavailable,
            ),
        };
        Arc::new(ended)
    }

    fn name(&self) -> &'static str {
        match self.channel {
            Channel::Own => "self",
            Channel::Peer => "peer",
        }
    }

    fn tell_captured(&self, captured: Option<&mut watch::Receiver<Captured>>) {
        if let Some(captured) = captured {
            let captured = captured.borrow_and_update().clone();
            let _ = self.news.send(News::Captured(captured));
        }
    }

    fn tell(&self, reading: Reading) {
        let _ = self.news.send(News::Level(self.channel, reading));
    }
}
