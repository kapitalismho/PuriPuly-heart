use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{
    BLOCK, Block, Boundary, Heard, Outcome, Piece, Position, Recognized, Recognizer, SegmentId,
    SpeechId,
};
use puripuly_base::{Channel, Clock};
use puripuly_listening::{Hearer, Plan, Tools, recognizer};
use puripuly_recognition::{self as recognition, Phase, Recognition, Service, Session, Terms};
use puripuly_secrets::SecretStore;
use puripuly_settings::Settings;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

use crate::hints::command_words;
use crate::machine::HOLD_MS;
use crate::plan::{Reason, Said};

const READY_WITHIN: Duration = Duration::from_secs(60);
const FAILED: Reason = Reason::Borrowed("recognition_failed");
const UNUSABLE: Reason = Reason::Borrowed("configuration_unavailable");
const SEGMENT: SegmentId = SegmentId {
    channel: Channel::Own,
    number: 1,
};

pub(crate) struct ForCommand {
    pub service: Arc<dyn Service>,
    pub words: Arc<[String]>,
}

impl Service for ForCommand {
    fn provider(&self) -> &str {
        self.service.provider()
    }

    fn terms(&self, channel: Channel) -> Terms {
        self.service.terms(channel)
    }

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, clock: Clock) -> Session {
        self.service
            .open_command(channel, recognizer, clock, self.words.clone())
    }

    fn left(&self, channel: Channel, returning: bool) {
        self.service.left(channel, returning);
    }
}

pub async fn recognize(
    tools: Tools,
    settings: Arc<Settings>,
    secrets: SecretStore,
    sound: UnboundedReceiver<Piece>,
) -> Result<Said, Reason> {
    let plan = Plan::recognizing(&settings, Channel::Own, &secrets).await;
    let (Hearer::Recognizer(description), Ok(keys), None) =
        (&plan.hearer, &plan.keys, plan.hearer.defect(Channel::Own))
    else {
        return Err(UNUSABLE);
    };
    let service = tools.service(Channel::Own, description, keys);
    let service = ForCommand {
        service,
        words: command_words(&settings, &description.vocabulary).into(),
    };
    let recognizer = Arc::new(recognizer(description, 0));
    recognize_with(service, recognizer, sound, tools.clock, plan.hearer.loads()).await
}

pub(crate) async fn recognize_with(
    service: ForCommand,
    recognizer: Arc<Recognizer>,
    sound: UnboundedReceiver<Piece>,
    clock: Clock,
    loads: bool,
) -> Result<Said, Reason> {
    let (recognition, recognized) = recognition::start(Channel::Own, clock);
    recognition.choose(recognizer, Arc::new(service));
    recognition.start();
    let text = transcribe(&recognition, recognized, sound, clock, loads).await;
    tokio::spawn(recognition.close());
    text
}

async fn transcribe(
    recognition: &Recognition,
    mut recognized: UnboundedReceiver<Recognized>,
    mut sound: UnboundedReceiver<Piece>,
    clock: Clock,
    loads: bool,
) -> Result<Said, Reason> {
    let mut status = recognition.watch();
    if loads {
        let settled =
            status.wait_for(|status| matches!(status.phase, Phase::Ready | Phase::Failed));
        let ready = timeout(READY_WITHIN, settled).await;
        if !matches!(ready, Ok(Ok(status)) if status.phase == Phase::Ready) {
            return Err(FAILED);
        }
    }
    let mut speech = Speech::new(recognition);
    let mut opened = loads;
    loop {
        tokio::select! {
            biased;
            Some(recognized) = recognized.recv() => {
                if let Recognized::Closed { speech: of, outcome, .. } = recognized {
                    return match (of, outcome) {
                        (SpeechId::Segment(_), Outcome::Final(transcript)) if speech.ended => {
                            said(&transcript.text)
                        }
                        _ => Err(FAILED),
                    };
                }
            }
            piece = sound.recv(), if !speech.ended => match piece {
                Some(piece) => speech.hear(piece),
                None if speech.at == 0 && speech.waiting.is_empty() => return Err(FAILED),
                None => speech.end(clock),
            },
            changed = status.changed() => {
                let phase = status.borrow_and_update().phase;
                if changed.is_err()
                    || phase == Phase::Failed
                    || opened && phase != Phase::Ready
                {
                    return Err(FAILED);
                }
                opened = phase == Phase::Ready;
            }
        }
    }
}

struct Speech<'a> {
    recognition: &'a Recognition,
    waiting: Vec<f32>,
    at: u64,
    ended: bool,
}

impl<'a> Speech<'a> {
    fn new(recognition: &'a Recognition) -> Self {
        recognition.heard(Heard::Began {
            segment: SEGMENT,
            onset: true,
            ends_after_ms: HOLD_MS,
            from: Position(0),
            lead: Vec::new(),
        });
        Self {
            recognition,
            waiting: Vec::with_capacity(BLOCK),
            at: 0,
            ended: false,
        }
    }

    fn hear(&mut self, piece: Piece) {
        let mut rest = &piece.samples[..];
        while !rest.is_empty() {
            let taken = rest.len().min(BLOCK - self.waiting.len());
            self.waiting.extend_from_slice(&rest[..taken]);
            rest = &rest[taken..];
            if self.waiting.len() == BLOCK {
                self.give(piece.heard);
            }
        }
    }

    fn give(&mut self, heard: puripuly_base::Time) {
        let block = Block {
            at: Position(self.at),
            heard,
            samples: self.waiting.as_slice().into(),
            likeness: 1.0,
            voiced: true,
        };
        self.at += self.waiting.len() as u64;
        self.waiting.clear();
        let segment = Some(SEGMENT);
        self.recognition.heard(Heard::Sound { segment, block });
    }

    fn end(&mut self, clock: Clock) {
        let at = clock.now();
        if !self.waiting.is_empty() {
            self.give(at);
        }
        self.ended = true;
        self.recognition.heard(Heard::Ended {
            segment: SEGMENT,
            boundary: Boundary::SourceEnded,
            silence_ms: 0,
            unfinished: false,
            at,
        });
    }
}

fn said(text: &str) -> Result<Said, Reason> {
    match text.trim() {
        "" => Err(FAILED),
        text => Ok(Said(text.into())),
    }
}
