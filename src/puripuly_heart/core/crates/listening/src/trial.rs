use std::sync::Arc;
use std::time::Duration;

use puripuly_audio::microphone::{Choice, Purpose, State as MicrophoneState};
use puripuly_audio::{Converter, Format};
use puripuly_base::speech::{
    BLOCK, Block, Boundary, Heard, Outcome, Position, RATE, Recognized, Recognizer, SegmentId,
};
use puripuly_base::{Channel, Clock, Failure, FailureCategory, Time};
use puripuly_recognition::{self as recognition, Phase, Service, Status, Stop};
use puripuly_speech::{Cutting, Level, Mute, Settings, Setup, Timeline};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::watch;
use tokio::time::timeout;

use crate::owner::Tools;
use crate::plan::{Hearer, Plan, Source};
use crate::service::recognizer;

const READY_WITHIN: Duration = Duration::from_secs(120);
const CLOSED_WITHIN: Duration = Duration::from_secs(1);
const ENDS_AFTER_MS: u64 = 60_000;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tried {
    pub microphone: MicrophoneState,
    pub opened: bool,
    pub levels: Vec<Level>,
}

pub async fn try_microphone(
    tools: &Tools,
    choice: Choice,
    settings: Settings,
    limit: Duration,
) -> Tried {
    let mut tried = Tried::default();
    let released = timeout(CLOSED_WITHIN, tools.microphone.released()).await;
    if released.is_err() {
        return tried;
    }
    let microphone = tools.microphone.trial(choice);
    let trying = async {
        let opening = tools.ears.clone().open(
            Channel::Own,
            Source::Microphone,
            microphone.clone(),
            Purpose::Check,
        );
        let Ok(opened) = opening.await else {
            return;
        };
        tried.opened = true;
        let timeline = Timeline::new(Channel::Own, tools.ears.numbers.clone(), tools.clock);
        let ear = timeline.listen(Setup {
            source: opened.source,
            settings: Settings {
                cutting: Cutting::Never,
                ..settings
            },
            mute: Mute::Open,
            silero: opened.silero,
            smart_turn: None,
        });
        let Ok((_ear, mut heard)) = ear else {
            return;
        };
        while let Some(heard) = heard.recv().await {
            if let Heard::Sound { block, .. } = heard {
                tried.levels.push(level(&block, settings.onset));
            }
        }
    };
    let _ = timeout(limit, trying).await;
    tried.microphone = microphone.state();
    microphone.close().await;
    tried
}

fn level(block: &Block, threshold: f64) -> Level {
    Level {
        peak: block
            .samples
            .iter()
            .fold(0.0, |peak, sample| sample.abs().max(peak)),
        likeness: block.likeness,
        threshold,
        voiced: f64::from(block.likeness) >= threshold,
    }
}

pub struct Probed {
    pub provider: Arc<str>,
    pub samples: usize,
    pub text_found: Result<bool, Failure>,
}

pub async fn probe(
    tools: &Tools,
    channel: Channel,
    plan: &Plan,
    sound: &[f32],
    rate: u32,
) -> Result<Probed, Failure> {
    let Hearer::Recognizer(description) = &plan.hearer else {
        return Err(no_backend());
    };
    if let Some(defect) = plan.hearer.defect(channel) {
        return Err(defect);
    }
    let keys = plan
        .keys
        .as_ref()
        .map_err(|failure| Failure::clone(failure))?;
    let service = tools.service(channel, description, keys);
    let recognizer = Arc::new(recognizer(description, 0));
    let loads = plan.hearer.loads();
    let blocks = blocks(sound, rate, tools.clock.now());
    asked(tools.clock, channel, recognizer, service, loads, blocks).await
}

async fn asked(
    clock: Clock,
    channel: Channel,
    recognizer: Arc<Recognizer>,
    service: Arc<dyn Service>,
    loads: bool,
    blocks: Vec<Block>,
) -> Result<Probed, Failure> {
    let (recognition, recognized) = recognition::start(channel, clock);
    let mut provider = recognizer.provider.clone();
    recognition.choose(recognizer, service);
    recognition.start();
    let samples = blocks.iter().map(|block| block.samples.len()).sum();
    let mut status = recognition.watch();
    if loads && let Err(failure) = loaded(&mut status).await {
        recognition.close().await;
        return Err(failure);
    }
    let segment = SegmentId { channel, number: 1 };
    recognition.heard(Heard::Began {
        segment,
        onset: true,
        ends_after_ms: ENDS_AFTER_MS,
        from: Position(0),
        lead: Vec::new(),
    });
    for block in blocks {
        recognition.heard(Heard::Sound {
            segment: Some(segment),
            block,
        });
    }
    recognition.heard(Heard::Ended {
        segment,
        boundary: Boundary::SourceEnded,
        silence_ms: 0,
        unfinished: false,
        at: clock.now(),
    });
    let finish = || recognition.stop(Stop::WhenFinished);
    let text_found = answered(recognized, &mut status, &mut provider, finish).await;
    recognition.close().await;
    text_found.map(|text_found| Probed {
        provider,
        samples,
        text_found,
    })
}

fn blocks(sound: &[f32], rate: u32, now: Time) -> Vec<Block> {
    let mut converter = Converter::new(Format { rate, channels: 1 });
    let mut samples = converter
        .convert(sound, now)
        .map_or_else(Vec::new, |piece| piece.samples);
    if rate as usize != RATE
        && let Some(rest) = converter.finish(now)
    {
        samples.extend(rest.samples);
    }
    samples
        .chunks(BLOCK)
        .enumerate()
        .map(|(index, samples)| Block {
            at: Position((index * BLOCK) as u64),
            heard: now,
            samples: samples.into(),
            likeness: 1.0,
            voiced: true,
        })
        .collect()
}

async fn loaded(status: &mut watch::Receiver<Status>) -> Result<(), Failure> {
    let settled = |status: &Status| matches!(status.phase, Phase::Ready | Phase::Failed);
    let settled = timeout(READY_WITHIN, status.wait_for(settled)).await;
    let failure = match settled {
        Ok(Ok(status)) if status.phase == Phase::Ready => return Ok(()),
        Ok(Ok(status)) => status.failure.clone(),
        _ => None,
    };
    Err(failure.unwrap_or_else(no_backend))
}

async fn answered(
    mut recognized: UnboundedReceiver<Recognized>,
    status: &mut watch::Receiver<Status>,
    provider: &mut Arc<str>,
    finish: impl FnOnce(),
) -> Result<Result<bool, Failure>, Failure> {
    let (mut found, mut failed, mut ready) = (false, None, false);
    let mut finish = Some(finish);
    loop {
        tokio::select! {
            biased;
            Some(recognized) = recognized.recv() => {
                let outcome = match recognized {
                    Recognized::Closed { outcome, .. } => outcome,
                    Recognized::Serving { server: Some(server), .. } => {
                        *provider = server.service;
                        continue;
                    }
                    _ => continue,
                };
                match outcome {
                    Outcome::Final(transcript) => found |= !transcript.text.trim().is_empty(),
                    Outcome::Partial(_, failure) | Outcome::Failed(failure) => {
                        failed = Some(failure);
                    }
                    _ => {}
                }
                if let Some(finish) = finish.take() {
                    finish();
                }
            }
            changed = status.changed() => {
                let status = status.borrow_and_update();
                ready |= status.phase == Phase::Ready;
                if changed.is_err() || status.phase == Phase::Off || status.phase == Phase::Failed {
                    break;
                }
            }
        }
    }
    match failed {
        Some(failure) if !ready && !found => Err(failure),
        Some(failure) if !found => Ok(Err(failure)),
        _ => Ok(Ok(found)),
    }
}

fn no_backend() -> Failure {
    Failure::new(
        "recognition_probe",
        "recognition_probe",
        "recognition_backend_unavailable",
        FailureCategory::Unavailable,
    )
}

#[cfg(test)]
mod tests {
    use puripuly_base::speech::{SourceLanguage, Transcript};
    use puripuly_recognition::stand_in::{Opened, StandIn, words};
    use puripuly_recognition::{Manners, News, Order, Speech, Terms};

    use super::*;

    async fn probed(manners: Manners, outcome: Outcome) -> Result<Probed, Failure> {
        let (service, mut opened) = StandIn::by_hand("rolling_free", Terms::default());
        let continuous = manners.continuous;
        let answering = async move {
            let Opened {
                mut orders, news, ..
            } = opened.recv().await.unwrap();
            news.send(News::Ready(manners)).unwrap();
            let mut speech = Speech::Unit(1);
            while let Some(order) = orders.recv().await {
                match order {
                    Order::Sound { segment, block } => {
                        let up_to = Position(block.at.0 + block.samples.len() as u64);
                        let segment = segment.filter(|_| !continuous);
                        news.send(News::Sent { segment, up_to }).unwrap();
                    }
                    Order::End { segment, .. } if !continuous => {
                        speech = Speech::Segment(segment);
                        break;
                    }
                    Order::Finish => break,
                    _ => {}
                }
            }
            let joined = Vec::new();
            news.send(News::Closed {
                speech,
                outcome,
                joined,
            })
            .unwrap();
            news.send(News::Released).unwrap();
            while orders.recv().await.is_some() {}
        };
        let recognizer = Recognizer {
            provider: "rolling_free".into(),
            revision: 0,
            source: SourceLanguage::Fixed("ko".into()),
        };
        let clock = Clock::default();
        let blocks = blocks(&[0.1; 16_000], RATE as u32, clock.now());
        let channel = Channel::Own;
        let asking = asked(clock, channel, recognizer.into(), service, false, blocks);
        let both = async { tokio::join!(asking, answering).0 };
        timeout(Duration::from_secs(5), both).await.expect("an end")
    }

    #[tokio::test]
    async fn only_words_that_were_finished_prove_recognition() {
        let failure = || Failure::new("test", "receive", "stt.gone", FailureCategory::Provider);
        let partial = Outcome::Partial(words("hel"), failure());
        for (outcome, expected) in [
            (Outcome::Final(words("hello")), Ok(true)),
            (Outcome::Final(words(" ")), Ok(false)),
            (Outcome::Final(Transcript::default()), Ok(false)),
            (Outcome::Empty, Ok(false)),
            (partial, Err("stt.gone")),
            (Outcome::Failed(failure()), Err("stt.gone")),
        ] {
            for member in [None, Some("gemini_transcribe")] {
                let manners = Manners {
                    continuous: member.is_some(),
                    member: member.map(Into::into),
                    ..Manners::default()
                };
                let probed = probed(manners, outcome.clone()).await.unwrap();
                assert_eq!(&*probed.provider, member.unwrap_or("rolling_free"));
                assert_eq!(probed.samples, 16_000);
                let found = probed.text_found.map_err(|failure| failure.code);
                assert_eq!(
                    found,
                    expected.map_err(Into::into),
                    "{outcome:?} {member:?}"
                );
            }
        }
    }
}
