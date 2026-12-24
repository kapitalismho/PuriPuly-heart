use std::sync::Arc;
use std::time::Duration;

use puripuly_audio::microphone::{Choice, Purpose, State as MicrophoneState};
use puripuly_audio::{Converter, Format};
use puripuly_base::speech::{
    BLOCK, Block, Boundary, Heard, Outcome, Position, RATE, Recognized, SegmentId,
};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_recognition::{self as recognition, Phase, Status, Stop};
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
    let (recognition, recognized) = recognition::start(channel, tools.clock);
    let service = tools.service(channel, description, keys);
    recognition.choose(Arc::new(recognizer(description, 0)), service);
    recognition.start();
    let blocks = blocks(sound, rate, tools.clock.now());
    let samples = blocks.iter().map(|block| block.samples.len()).sum();
    let mut status = recognition.watch();
    if plan.hearer.loads()
        && let Err(failure) = loaded(&mut status).await
    {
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
        at: tools.clock.now(),
    });
    let text_found = answered(recognized, &mut status, || {
        recognition.stop(Stop::WhenFinished);
    })
    .await;
    recognition.close().await;
    text_found.map(|text_found| Probed {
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
    finish: impl FnOnce(),
) -> Result<Result<bool, Failure>, Failure> {
    let (mut found, mut failed, mut ready) = (false, None, false);
    let mut finish = Some(finish);
    loop {
        tokio::select! {
            biased;
            Some(recognized) = recognized.recv() => {
                let Recognized::Closed { outcome, .. } = recognized else {
                    continue;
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
