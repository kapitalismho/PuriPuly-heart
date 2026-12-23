use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use puripuly_base::speech::{
    Block, Boundary, LanguageRun, Outcome, Position, SegmentId, SpeakerRun, SpeechId, Transcript,
};
use puripuly_base::{Failure, Time};

use crate::machine::{Choice, SessionId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct End {
    pub(crate) at: Time,
    pub(crate) boundary: Boundary,
    pub(crate) silence_ms: u64,
    pub(crate) length_ms: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Guess {
    pub(crate) transcript: Transcript,
    pub(crate) settled: usize,
    pub(crate) early: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) payloads: u64,
    pub(crate) samples: u64,
    pub(crate) content: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Segment {
    pub(crate) id: SegmentId,
    pub(crate) from: Position,
    pub(crate) ends_after_ms: u64,
    pub(crate) waiting: VecDeque<Block>,
    pub(crate) ordered: usize,
    pub(crate) session: Option<SessionId>,
    pub(crate) sent_to: Option<Position>,
    pub(crate) blocks: u32,
    pub(crate) content: u64,
    pub(crate) end: Option<End>,
    pub(crate) end_ordered: Option<Time>,
    pub(crate) due: Option<Time>,
    pub(crate) joins: Option<Vec<SegmentId>>,
    pub(crate) tally: Tally,
}

impl Segment {
    pub(crate) fn waiting_samples(&self) -> usize {
        self.waiting.iter().map(|block| block.samples.len()).sum()
    }

    pub(crate) fn unsent_span(&self) -> Range<Position> {
        match (self.waiting.front(), self.waiting.back()) {
            (Some(first), Some(last)) => first.at..end_of(last),
            _ => Position::default()..Position::default(),
        }
    }

    pub(crate) fn sent(&mut self, up_to: Position) {
        while self.ordered > 0
            && let Some(block) = self.waiting.front()
            && end_of(block) <= up_to
        {
            let samples = block.samples.len() as u64;
            self.tally.payloads += 1;
            self.tally.samples += samples;
            if block.at >= self.from {
                self.tally.content += samples;
            }
            self.waiting.pop_front();
            self.ordered -= 1;
        }
        self.sent_to = self.sent_to.max(Some(up_to));
    }

    pub(crate) fn give_back(&mut self) {
        self.session = None;
        self.ordered = 0;
        self.end_ordered = None;
        self.due = None;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Work {
    Segment(Box<Segment>),
    Unit {
        session: SessionId,
        number: u64,
        since: Time,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Line {
    pub(crate) speech: SpeechId,
    pub(crate) choice: Arc<Choice>,
    pub(crate) work: Work,
    pub(crate) guess: Option<Guess>,
    pub(crate) unsaid: Option<Guess>,
    pub(crate) freezes: bool,
    pub(crate) outcome: Option<(Outcome, Vec<SegmentId>)>,
    pub(crate) forced: bool,
}

impl Line {
    pub(crate) fn new(speech: SpeechId, choice: Arc<Choice>, work: Work) -> Self {
        Self {
            speech,
            choice,
            work,
            guess: None,
            unsaid: None,
            freezes: false,
            outcome: None,
            forced: false,
        }
    }

    pub(crate) fn open_segment(&mut self) -> Option<&mut Segment> {
        match &mut self.work {
            Work::Segment(segment) if self.outcome.is_none() => Some(segment),
            _ => None,
        }
    }

    pub(crate) fn unresolved(&self) -> Option<&Segment> {
        match &self.work {
            Work::Segment(segment) if self.outcome.is_none() => Some(segment),
            _ => None,
        }
    }

    pub(crate) fn may_close(&self) -> bool {
        self.forced
            || match &self.work {
                Work::Segment(segment) => segment.end.is_some(),
                Work::Unit { .. } => true,
            }
    }

    pub(crate) fn close(&mut self, outcome: Outcome) {
        self.outcome = Some((outcome, Vec::new()));
    }

    pub(crate) fn fail(&mut self, failure: Failure, unsettled_too: bool) {
        let outcome = match self.guess.take() {
            Some(guess) => {
                let settled = &guess.transcript.text[..guess.settled];
                let end = if unsettled_too && settled.trim().is_empty() {
                    guess.transcript.text.len()
                } else {
                    guess.settled
                };
                salvage(guess.transcript, end, failure)
            }
            None => Outcome::Failed(failure),
        };
        self.close(outcome);
    }
}

pub(crate) fn end_of(block: &Block) -> Position {
    Position(block.at.0 + block.samples.len() as u64)
}

pub(crate) fn without_outer_space(outcome: Outcome) -> Outcome {
    match outcome {
        Outcome::Final(transcript) => {
            let kept = words(&transcript.text);
            if kept.is_empty() {
                Outcome::Empty
            } else {
                Outcome::Final(cut(transcript, kept))
            }
        }
        Outcome::Partial(transcript, failure) => {
            let end = transcript.text.len();
            salvage(transcript, end, failure)
        }
        outcome => outcome,
    }
}

fn words(text: &str) -> Range<usize> {
    text.len() - text.trim_start().len()..text.trim_end().len()
}

fn salvage(transcript: Transcript, end: usize, failure: Failure) -> Outcome {
    let kept = words(&transcript.text[..end]);
    if kept.is_empty() {
        return Outcome::Failed(failure);
    }
    Outcome::Partial(cut(transcript, kept), failure)
}

fn cut(transcript: Transcript, kept: Range<usize>) -> Transcript {
    if kept.len() == transcript.text.len() {
        return transcript;
    }
    let inside = |run: &Range<usize>| {
        let start = run.start.max(kept.start);
        let end = run.end.min(kept.end);
        (start < end).then(|| start - kept.start..end - kept.start)
    };
    Transcript {
        text: transcript.text[kept.clone()].into(),
        languages: transcript
            .languages
            .iter()
            .filter_map(|run| {
                Some(LanguageRun {
                    text: inside(&run.text)?,
                    language: run.language.clone(),
                })
            })
            .collect(),
        speakers: transcript
            .speakers
            .iter()
            .filter_map(|run| {
                Some(SpeakerRun {
                    text: inside(&run.text)?,
                    ..run.clone()
                })
            })
            .collect(),
        detected: transcript.detected,
    }
}
