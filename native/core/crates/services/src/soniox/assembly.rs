use std::ops::Range;
use std::sync::Arc;

use puripuly_base::speech::{LanguageRun, Speaker, SpeakerRun, Transcript};

const MOST_RUNS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Hearing {
    pub languages: bool,
    pub speakers: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Voice {
    Known(String),
    Missing,
    Malformed,
}

pub(super) struct Token<'a> {
    pub text: &'a str,
    pub language: String,
    pub voice: Voice,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
}

#[derive(Clone)]
struct Turn {
    text: Range<usize>,
    voice: Voice,
    start_ms: Option<u64>,
    end_ms: Option<u64>,
    overlaps: bool,
}

#[derive(Clone, Default)]
pub(super) struct Assembly {
    text: String,
    languages: Vec<(Range<usize>, String)>,
    turns: Vec<Turn>,
    tokens: usize,
    ended_ms: Option<u64>,
}

impl Assembly {
    pub(super) fn tokens(&self) -> usize {
        self.tokens
    }

    pub(super) fn push(&mut self, token: Token) {
        let from = self.text.len();
        self.text.push_str(token.text);
        let text = from..self.text.len();
        let overlaps = self.tokens > 0
            && match (self.ended_ms, token.start_ms) {
                (Some(ended), Some(starts)) => starts < ended,
                _ => true,
            };
        self.tokens += 1;
        self.ended_ms = token.end_ms;
        match self.languages.last_mut() {
            _ if text.is_empty() => {}
            Some((run, language)) if *language == token.language => run.end = text.end,
            _ => self.languages.push((text.clone(), token.language)),
        }
        match self.turns.last_mut() {
            Some(turn) if turn.voice == token.voice => {
                turn.text.end = text.end;
                turn.end_ms = token.end_ms;
                turn.overlaps |= overlaps;
            }
            _ => self.turns.push(Turn {
                text,
                voice: token.voice,
                start_ms: token.start_ms,
                end_ms: token.end_ms,
                overlaps,
            }),
        }
    }

    pub(super) fn transcript(
        &self,
        unsettled: &str,
        hearing: Hearing,
        scope: &Arc<str>,
    ) -> (Transcript, usize) {
        let whole = [self.text.as_str(), unsettled].concat();
        let from = whole.len() - whole.trim_start().len();
        let text = whole.trim();
        let settled = self.text.trim_end().len().saturating_sub(from);
        let within = |run: &Range<usize>| {
            let run = run.start.max(from) - from..run.end.min(from + settled).saturating_sub(from);
            (run.start < run.end).then_some(run)
        };
        let languages = self
            .languages
            .iter()
            .filter(|(_, language)| hearing.languages && !language.is_empty())
            .filter_map(|(run, language)| {
                Some(LanguageRun {
                    text: within(run)?,
                    language: language.as_str().into(),
                })
            })
            .collect::<Vec<_>>();
        let mut turns: Vec<(&Turn, Range<usize>, Option<u64>, bool)> = Vec::new();
        for turn in self.turns.iter().filter(|_| hearing.speakers) {
            let Some(text) = within(&turn.text) else {
                continue;
            };
            match turns.last_mut() {
                Some((first, whole, end_ms, overlaps)) if first.voice == turn.voice => {
                    whole.end = text.end;
                    *end_ms = turn.end_ms;
                    *overlaps |= turn.overlaps;
                }
                _ => turns.push((turn, text, turn.end_ms, turn.overlaps)),
            }
        }
        let transcript = Transcript {
            text: text.into(),
            languages: if languages.len() > MOST_RUNS {
                Arc::default()
            } else {
                languages.into()
            },
            speakers: if turns.len() > MOST_RUNS {
                Arc::new([SpeakerRun {
                    text: 0..settled,
                    speaker: None,
                    spoken_ms: None,
                    overlaps: false,
                }])
            } else {
                turns
                    .into_iter()
                    .map(|(turn, text, end_ms, overlaps)| SpeakerRun {
                        text,
                        speaker: match &turn.voice {
                            Voice::Known(label) => Some(Speaker {
                                service: super::PROVIDER.into(),
                                scope: Arc::clone(scope),
                                label: label.as_str().into(),
                            }),
                            Voice::Missing | Voice::Malformed => None,
                        },
                        spoken_ms: turn.start_ms.zip(end_ms).map(|(start, end)| start..end),
                        overlaps,
                    })
                    .collect()
            },
            detected: None,
        };
        (transcript, settled)
    }
}
