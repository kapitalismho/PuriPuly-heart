use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, LazyLock};

use puripuly_base::speech::{
    BLOCK, Block, Boundary, Heard, Interruption, Piece, Position, RATE, SegmentId,
};
use puripuly_base::{Channel, Failure, Time};

use crate::cut::{PauseId, Unanswered, Verdict};
use crate::journal::Journal;
use crate::machine::{Effect, Event, Machine};
use crate::mute::Mute;
use crate::settings::{Cutting, Settings};
use crate::silero::Silero;
use crate::smart_turn::{Answer, SmartTurn, SmartTurnModel};

static SILENCE: LazyLock<Arc<[f32]>> = LazyLock::new(|| Arc::from([0.0; BLOCK]));

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Level {
    pub peak: f32,
    pub likeness: f32,
    pub threshold: f64,
    pub voiced: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Numbers(Arc<AtomicU64>);

impl Numbers {
    fn next(&self, channel: Channel) -> SegmentId {
        SegmentId {
            channel,
            number: self.0.fetch_add(1, Ordering::Relaxed) + 1,
        }
    }
}

pub enum Judge {
    None,
    Beside {
        smart_turn: SmartTurn,
        sender: Sender<Answer>,
        answers: Receiver<Answer>,
    },
    Here(Box<SmartTurnModel>),
}

impl Judge {
    pub fn beside(smart_turn: Option<SmartTurn>) -> Self {
        smart_turn.map_or(Self::None, |smart_turn| {
            let (sender, answers) = mpsc::channel();
            Self::Beside {
                smart_turn,
                sender,
                answers,
            }
        })
    }

    fn ask(&mut self, pause: PauseId, sound: Vec<f32>) -> Option<Result<f32, Unanswered>> {
        match self {
            Self::None => Some(Err(Unanswered::Unavailable)),
            Self::Beside {
                smart_turn, sender, ..
            } => smart_turn.ask(pause, sound, sender).err().map(Err),
            Self::Here(model) => Some(model.score(&sound).map_err(|_| Unanswered::Failed)),
        }
    }
}

pub struct Hearing {
    channel: Channel,
    machine: Machine,
    silero: Silero,
    judge: Judge,
    numbers: Numbers,
    open: Option<SegmentId>,
    mute: Mute,
    muted: bool,
    rest: Vec<f32>,
    rest_at: Position,
    rest_began: Time,
    rest_heard: Time,
    level: Level,
    scored: bool,
    journal: Option<Journal>,
    passing: Option<u64>,
}

type Out<'a> = &'a mut dyn FnMut(Heard);

impl Hearing {
    pub fn new(
        channel: Channel,
        settings: Settings,
        mute: Mute,
        silero: Silero,
        judge: Judge,
        numbers: Numbers,
    ) -> Self {
        Self {
            channel,
            machine: Machine::new(settings),
            silero,
            judge,
            numbers,
            open: None,
            mute,
            muted: false,
            rest: Vec::with_capacity(BLOCK),
            rest_at: Position(0),
            rest_began: Time::ZERO,
            rest_heard: Time::ZERO,
            level: Level::default(),
            scored: false,
            journal: (channel == Channel::Peer).then(Journal::default),
            passing: None,
        }
    }

    pub fn level(&self) -> Level {
        self.level
    }

    pub fn measured(&mut self) -> bool {
        std::mem::take(&mut self.scored) || self.passing.is_some()
    }

    pub fn open(&self) -> Option<SegmentId> {
        self.open
    }

    pub fn muted(&self) -> bool {
        self.muted
    }

    pub fn next_wake(&self) -> Option<Time> {
        self.machine.next_wake()
    }

    pub fn mute(&mut self, mute: Mute) {
        self.mute = mute;
    }

    pub fn share(&mut self, shared: bool) {
        self.machine.on_event(Time::ZERO, Event::Shared(shared));
    }

    pub fn change(&mut self, settings: Settings) {
        self.machine.on_event(Time::ZERO, Event::Changed(settings));
        if let Some(journal) = &mut self.journal {
            journal.renewed();
        }
    }

    pub fn piece(&mut self, piece: &Piece, out: Out) -> Result<(), Failure> {
        let mut rest = &piece.samples[..];
        while !rest.is_empty() {
            if self.rest.is_empty() {
                self.rest_at = Position(piece.at.0 + (piece.samples.len() - rest.len()) as u64);
                self.rest_began = before(piece.heard, rest.len());
            }
            let (taken, left) = rest.split_at(rest.len().min(BLOCK - self.rest.len()));
            self.rest.extend_from_slice(taken);
            rest = left;
            self.rest_heard = before(piece.heard, rest.len());
            if self.rest.len() == BLOCK {
                self.score(BLOCK, out)?;
            }
        }
        Ok(())
    }

    pub fn interrupted(&mut self, now: Time, interruption: Interruption, out: Out) {
        self.rest.clear();
        self.apply(now, Event::Interrupted(interruption), out);
        self.flush("discontinuity");
    }

    pub fn pass_speech(&mut self) {
        self.passing = Some(0);
    }

    pub fn break_off(&mut self, now: Time, out: Out) {
        self.rest.clear();
        self.passing = None;
        self.apply(now, Event::Ended, out);
        self.flush("discontinuity");
    }

    pub fn wait(&mut self, now: Time, out: Out) {
        self.collect_answers(now, out);
        while let Some(wake) = self.machine.next_wake()
            && wake <= now
        {
            self.apply(wake, Event::Tick, out);
        }
    }

    pub fn end(&mut self, now: Time, out: Out) -> Result<(), Failure> {
        let length = self.rest.len();
        if length > 0 && self.machine.following() {
            self.rest.resize(BLOCK, 0.0);
            self.score(length, out)?;
        } else if length > 0 {
            let block = Block {
                at: self.rest_at,
                heard: self.rest_heard,
                samples: Arc::from(&self.rest[..]),
                likeness: 0.0,
                voiced: false,
            };
            self.rest.clear();
            let muted = self.closes(now);
            self.apply(now, Event::Rest { block, muted }, out);
        }
        self.apply(now, Event::Ended, out);
        self.flush("eof");
        Ok(())
    }

    fn closes(&self, now: Time) -> bool {
        let direct = self.machine.settings().cutting == Cutting::Never;
        self.mute.closes(now, direct)
    }

    fn score(&mut self, length: usize, out: Out) -> Result<(), Failure> {
        let heard = self.rest_heard;
        self.wait(heard, out);
        self.muted = self.closes(heard);
        let sound = self
            .rest
            .first_chunk_mut::<BLOCK>()
            .expect("a full block is waiting");
        if self.muted {
            sound.fill(0.0);
        }
        let likeness = self.silero.score(sound)?;
        if let Some(quiet) = self.passing {
            self.rest.clear();
            let settings = self.machine.settings();
            let quiet = if f64::from(likeness) < settings.exit() {
                quiet + 1
            } else {
                0
            };
            self.passing = (quiet < settings.hangover_blocks().max(1)).then_some(quiet);
            if self.passing.is_none() {
                self.apply(heard, Event::Ended, out);
            }
            return Ok(());
        }
        let samples = if self.muted && length == BLOCK {
            SILENCE.clone()
        } else {
            Arc::from(&sound[..length])
        };
        self.level.peak = samples
            .iter()
            .fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
            .min(1.0);
        self.level.likeness = likeness;
        self.scored = true;
        self.rest.clear();
        let block = Block {
            at: self.rest_at,
            heard,
            samples,
            likeness,
            voiced: false,
        };
        let (began, muted) = (self.rest_began, self.muted);
        self.apply(
            heard,
            Event::Scored {
                block,
                began,
                muted,
            },
            out,
        );
        Ok(())
    }

    fn collect_answers(&mut self, now: Time, out: Out) {
        while let Judge::Beside { answers, .. } = &self.judge
            && let Ok(answer) = answers.try_recv()
        {
            self.apply(
                now,
                Event::Answered(answer.pause, answer.at, answer.score),
                out,
            );
        }
    }

    fn apply(&mut self, now: Time, event: Event, out: Out) {
        let samples = match (&event, &self.journal) {
            (Event::Scored { block, .. }, Some(_)) => Some(block.samples.clone()),
            _ => None,
        };
        for effect in self.machine.on_event(now, event) {
            match effect {
                Effect::Observed(observed) => {
                    self.level.threshold = observed.threshold;
                    self.level.voiced = observed.voiced;
                    if let (Some(journal), Some(samples)) = (&mut self.journal, &samples) {
                        let rising = self.machine.rising();
                        let settings = self.machine.settings();
                        journal.block(samples, self.level.likeness, &observed, settings, rising);
                    }
                }
                Effect::Began {
                    onset,
                    ends_after_ms,
                    from,
                    lead,
                } => {
                    let segment = self.numbers.next(self.channel);
                    self.open = Some(segment);
                    if let Some(journal) = &mut self.journal {
                        journal.committed(segment, onset, self.machine.settings());
                    }
                    if onset {
                        log::info!("[{} · VAD] Speech started.", self.label());
                    } else {
                        log::info!("[{} · VAD] Segment continued after rollover.", self.label());
                    }
                    out(Heard::Began {
                        segment,
                        onset,
                        ends_after_ms,
                        from,
                        lead,
                    });
                }
                Effect::Sound { inside, block } => out(Heard::Sound {
                    segment: self.open.filter(|_| inside),
                    block,
                }),
                Effect::Ended {
                    boundary,
                    silence_ms,
                    unfinished,
                    at,
                } => {
                    if silence_ms > 0 {
                        log::info!(
                            "[{} · VAD] Speech ended. Trailing silence {silence_ms} ms.",
                            self.label()
                        );
                    } else {
                        log::info!("[{} · VAD] Speech ended.", self.label());
                    }
                    if let Some(segment) = self.open.take() {
                        out(Heard::Ended {
                            segment,
                            boundary,
                            silence_ms,
                            unfinished,
                            at,
                        });
                    }
                    if boundary == Boundary::Pause
                        && let Some(journal) = &mut self.journal
                    {
                        journal.renewed();
                    }
                }
                Effect::Interrupted(interruption) => out(Heard::Interrupted(interruption)),
                Effect::ForgetSound => self.silero.forget(),
                Effect::Prepare => {
                    if let Judge::Beside { smart_turn, .. } = &self.judge {
                        smart_turn.prepare();
                    }
                }
                Effect::Ask(pause, sound) => {
                    if let Some(answer) = self.judge.ask(pause, sound) {
                        self.machine
                            .on_event(now, Event::Answered(pause, now, answer));
                    }
                }
                Effect::Decided(verdict) => match verdict {
                    Verdict::Continues => log::info!("[Peer · SmartTurn] Continue speaking."),
                    Verdict::Complete => log::info!("[Peer · SmartTurn] Turn complete."),
                    Verdict::Unavailable(reason) => log::info!(
                        "[Peer · SmartTurn] Decision unavailable ({}).",
                        reason.as_str()
                    ),
                },
            }
        }
    }

    fn label(&self) -> &'static str {
        match self.channel {
            Channel::Own => "Self",
            Channel::Peer => "Peer",
        }
    }

    fn flush(&mut self, reason: &str) {
        let rising = self.machine.rising();
        if let Some(journal) = &mut self.journal {
            journal.flush(reason, rising);
        }
    }
}

fn before(heard: Time, samples: usize) -> Time {
    Time(heard.0.saturating_sub((samples * 1000 / RATE) as u64))
}
