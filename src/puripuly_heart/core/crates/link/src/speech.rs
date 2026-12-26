use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use puripuly_base::speech::{
    Boundary, Outcome, Recognized, SegmentId, Server, SpeechId, Transcript,
};
use puripuly_base::{Channel, Time};

use crate::rest::after;
use crate::session::ScopeNumber;
use crate::wire::{Sealed, Unit, is_space};

const GEMINI: &str = "gemini_transcribe";
const FREE_TIER: &str = "rolling_free";
const MOST_PIECES: usize = 4_096;
const MOST_SAID: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Scope {
    number: ScopeNumber,
    since: Time,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Talk {
    provider: Arc<str>,
    since: Time,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Piece {
    began: Time,
    gap_ms: Option<u64>,
    ended: Option<(Time, bool)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Said {
    segment: SegmentId,
    text: Arc<str>,
    whole: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Speaking {
    scope: Option<Scope>,
    talk: Option<Talk>,
    server: Option<Server>,
    failed: bool,
    pieces: BTreeMap<SegmentId, Piece>,
    said: VecDeque<Said>,
    last_end: Option<Time>,
}

impl Speaking {
    pub fn set_scope(&mut self, now: Time, scope: Option<ScopeNumber>) {
        self.scope = scope.map(|number| Scope { number, since: now });
        self.forget();
    }

    pub fn set_talk(&mut self, now: Time, provider: Option<Arc<str>>) {
        if self.talk.as_ref().map(|talk| &talk.provider) != provider.as_ref() {
            self.failed = false;
            self.talk = provider.map(|provider| Talk {
                provider,
                since: now,
            });
            self.forget();
        }
    }

    pub fn scope(&self) -> Option<ScopeNumber> {
        self.scope.map(|scope| scope.number)
    }

    pub fn since(&self) -> Option<Time> {
        let (scope, talk) = self.scope.zip(self.talk.as_ref())?;
        Some(scope.since.max(talk.since))
    }

    pub fn ready(&self) -> bool {
        let (Some(since), Some(talk)) = (self.since(), &self.talk) else {
            return false;
        };
        let service = self.server.as_ref().map(|server| &server.service);
        match &**service.unwrap_or(&talk.provider) {
            GEMINI => self.whole_from(since).is_some(),
            service => !self.failed && service != FREE_TIER,
        }
    }

    fn whole_from(&self, since: Time) -> Option<u64> {
        let stream = self.server.as_ref()?.stream?;
        stream
            .heard_from
            .is_some_and(|heard| heard >= since)
            .then_some(stream.from_number)
    }

    fn forget(&mut self) {
        self.pieces.clear();
        self.said.iter_mut().for_each(|said| said.whole = false);
        self.last_end = None;
    }

    fn rest(&self, text: &Arc<str>, joined: &[SegmentId]) -> Option<Arc<str>> {
        if joined.is_empty() {
            return Some(text.clone());
        }
        let mut before = String::new();
        let mut whole = true;
        for segment in joined {
            let said = self.said.iter().find(|said| said.segment == *segment)?;
            before.push_str(&said.text);
            whole &= said.whole;
        }
        match after(text, &before) {
            Some(rest) if whole || rest.exact && !before.is_empty() => Some(rest.text.into()),
            _ => whole.then(|| text.clone()),
        }
    }

    fn remember(&mut self, segment: SegmentId, text: Arc<str>, whole: bool) {
        if self.said.len() == MOST_SAID {
            self.said.pop_front();
        }
        self.said.push_back(Said {
            segment,
            text,
            whole,
        });
    }

    pub fn recognized(&mut self, now: Time, recognized: &Recognized) -> Option<Unit> {
        match recognized {
            Recognized::Serving {
                channel: Channel::Own,
                server,
            } => {
                self.server.clone_from(server);
                self.failed &= server.is_none();
            }
            Recognized::Interrupted {
                channel: Channel::Own,
                ..
            } => {
                self.pieces.retain(|_, piece| piece.ended.is_some());
                self.last_end = None;
            }
            Recognized::Began {
                segment,
                heard_from,
                at,
                ..
            } if segment.channel == Channel::Own => {
                let gap_ms = self.last_end.map(|end| at.since(end));
                if self.since().is_none_or(|since| *heard_from < since)
                    || self.pieces.len() >= MOST_PIECES
                {
                    self.last_end = None;
                    return None;
                }
                let piece = Piece {
                    began: *at,
                    gap_ms,
                    ended: None,
                };
                self.pieces.insert(*segment, piece);
            }
            Recognized::Ended {
                segment,
                at,
                boundary,
                silence_ms,
                ..
            } if segment.channel == Channel::Own => {
                let end = Time(at.0.saturating_sub(*silence_ms));
                let sealed = matches!(boundary, Boundary::Silence | Boundary::Pause);
                self.last_end = None;
                if let Some(piece) = self.pieces.get_mut(segment) {
                    if sealed && end >= piece.began {
                        piece.ended = Some((end, *boundary == Boundary::Pause));
                        self.last_end = Some(end);
                    } else {
                        self.pieces.remove(segment);
                    }
                }
            }
            Recognized::Closed {
                speech: SpeechId::Segment(segment),
                outcome,
                joined,
                ..
            } if segment.channel == Channel::Own => {
                match outcome {
                    Outcome::Final(_) | Outcome::Empty => self.failed = false,
                    Outcome::Failed(_) | Outcome::Partial(..) => self.failed = true,
                    _ => {}
                }
                let piece = self.pieces.remove(segment);
                let ended = piece.and_then(|piece| Some((piece.gap_ms, piece.ended?)));
                let text = match outcome {
                    Outcome::Final(Transcript { text, .. }) => self.rest(text, joined),
                    _ => Some("".into()),
                };
                let known = text.is_some();
                let text = text.unwrap_or_default();
                self.remember(*segment, text.clone(), known && ended.is_some());
                let (gap_ms, (end, at_pause)) = ended?;
                let sealed = Sealed { gap_ms, at_pause };
                let id = format!("s{}", segment.number);
                return unit(text, id, now.since(end), Some(sealed));
            }
            Recognized::Closed {
                speech:
                    SpeechId::Unit {
                        channel: Channel::Own,
                        stream,
                        number,
                    },
                outcome,
                voiced_to,
                ..
            } => {
                let from = self.since().and_then(|since| self.whole_from(since))?;
                if *stream < from {
                    return None;
                }
                let Outcome::Final(Transcript { text, .. }) = outcome else {
                    return None;
                };
                let delay_ms = voiced_to.map_or(0, |end| now.since(end));
                return unit(text.clone(), format!("u{stream}.{number}"), delay_ms, None);
            }
            _ => {}
        }
        None
    }
}

fn unit(text: Arc<str>, id: String, delay_ms: u64, sealed: Option<Sealed>) -> Option<Unit> {
    (!text.chars().all(is_space)).then(|| Unit {
        id: id.into(),
        text,
        delay_ms,
        sealed,
    })
}
