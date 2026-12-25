use std::sync::Arc;

use puripuly_base::speech::{
    LanguageRun, Outcome, Recognized, Recognizer, SegmentId, SpeechId, Transcript,
};
use puripuly_base::{Time, TurnId};

use crate::machine::{Effect, Shared, TypingReason};
use crate::own::Own;
use crate::text::{
    add_language, cut_languages, has_words, heard_languages, is_space, needs_space, told_languages,
    trimmed, without_loose_marks,
};

pub const GRACE_MS: u64 = 400;
pub const PATIENCE_MS: u64 = 3_000;
const CONFIRMED_MS: u64 = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Hold {
    Speaking,
    Until(Time),
    Released,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Segment {
    id: SegmentId,
    recognizer: Arc<Recognizer>,
    began: Time,
    ended: Option<Time>,
    hold: Hold,
    used: usize,
    known: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Part {
    speech: SpeechId,
    text: String,
    heard: Vec<LanguageRun>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Open {
    recognizer: Arc<Recognizer>,
    stream: Option<(u64, Time)>,
    parts: Vec<Part>,
    awaits: Option<(SegmentId, Time)>,
    grace: Option<Time>,
}

struct Words<'a> {
    transcript: &'a Transcript,
    upto: usize,
    confirmed: bool,
    joined: &'a [SegmentId],
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Gathering {
    segments: Vec<Segment>,
    open: Option<Open>,
    early: Option<(SegmentId, TurnId)>,
    streamed: Option<Time>,
}

impl Gathering {
    pub fn start_over(&mut self) {
        for segment in &mut self.segments {
            segment.hold = Hold::Released;
            segment.used = segment.known;
        }
        self.open = None;
        self.early = None;
    }

    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    pub fn awaits_words(&self) -> bool {
        let ended = |segment: &Segment| segment.hold != Hold::Speaking;
        self.streamed.is_some() || self.segments.iter().any(ended)
    }

    pub fn wakes(&self) -> impl Iterator<Item = Time> {
        let holds = self
            .segments
            .iter()
            .filter_map(|segment| match segment.hold {
                Hold::Until(until) => Some(until),
                _ => None,
            });
        let open = self.open.iter().flat_map(|open| {
            let awaits = open.awaits.map(|(_, until)| until);
            let deadline = open.stream.map(|(_, until)| until);
            [awaits, deadline, open.grace].into_iter().flatten()
        });
        holds.chain(open).chain(self.streamed)
    }

    pub fn holding(&self) -> Vec<SegmentId> {
        let open = self.open.iter().filter(|open| open.stream.is_none());
        open.flat_map(|open| &open.parts)
            .filter_map(|part| match part.speech {
                SpeechId::Segment(segment) => Some(segment),
                SpeechId::Unit { .. } => None,
            })
            .collect()
    }

    fn segment(&mut self, id: SegmentId) -> Option<&mut Segment> {
        self.segments.iter_mut().find(|segment| segment.id == id)
    }
}

impl Own {
    pub fn recognized(&mut self, now: Time, shared: &mut Shared, heard: Recognized) {
        match heard {
            Recognized::Began {
                segment,
                at,
                recognizer,
                ..
            } => self.speech.segments.push(Segment {
                id: segment,
                recognizer,
                began: at,
                ended: None,
                hold: Hold::Speaking,
                used: 0,
                known: 0,
            }),
            Recognized::Ended { segment, at, .. } => self.ended(now, at, shared, segment),
            Recognized::Guess {
                speech: SpeechId::Segment(segment),
                transcript,
                early: true,
                ..
            } => self.guessed_early(now, shared, segment, &transcript),
            Recognized::Guess {
                speech: SpeechId::Segment(segment),
                transcript,
                settled,
                ..
            } => self.contribute(
                now,
                shared,
                segment,
                Words {
                    transcript: &transcript,
                    upto: settled,
                    confirmed: false,
                    joined: &[],
                },
            ),
            Recognized::Closed {
                speech: SpeechId::Segment(segment),
                outcome,
                joined,
                ..
            } => {
                let text = match &outcome {
                    Outcome::Final(transcript) => Some((transcript, true)),
                    Outcome::Partial(transcript, _) => Some((transcript, false)),
                    _ => None,
                };
                if let Some((transcript, confirmed)) = text {
                    let words = Words {
                        transcript,
                        upto: transcript.text.len(),
                        confirmed,
                        joined: &joined,
                    };
                    self.contribute(now, shared, segment, words);
                }
                self.discard_early(shared, segment);
                if matches!(outcome, Outcome::Streamed) {
                    self.speech.streamed = Some(now.after(PATIENCE_MS));
                }
                self.speech.segments.retain(|known| known.id != segment);
                self.settle(now, shared);
            }
            Recognized::Closed {
                speech: speech @ SpeechId::Unit { stream, .. },
                recognizer,
                outcome: Outcome::Final(transcript),
                ..
            } => self.unit(now, shared, speech, stream, recognizer, &transcript),
            Recognized::Serving { .. }
            | Recognized::Interrupted { .. }
            | Recognized::Closed { .. }
            | Recognized::Guess { .. }
            | Recognized::Frozen { .. }
            | Recognized::Speakers(_) => {}
        }
    }

    fn ended(&mut self, now: Time, at: Time, shared: &mut Shared, id: SegmentId) {
        let speech = &mut self.speech;
        let Some(segment) = speech.segments.iter_mut().find(|segment| segment.id == id) else {
            return;
        };
        self.speaking = true;
        shared.tell(Effect::Typing(TypingReason::Speaking, true));
        segment.ended = Some(now);
        let mut follows = false;
        if let Some(open) = &mut speech.open {
            if open.awaits.take_if(|(awaited, _)| *awaited == id).is_some() {
                open.grace = Some(now.after(GRACE_MS));
            }
            follows = open.stream.is_some() && open.recognizer == segment.recognizer;
        }
        if segment.hold == Hold::Speaking {
            segment.hold = if follows || at.since(segment.began) < CONFIRMED_MS {
                Hold::Released
            } else {
                Hold::Until(now.after(PATIENCE_MS))
            };
            if follows && let Some(open) = &mut speech.open {
                open.grace = Some(now.after(GRACE_MS));
            }
        }
        self.settle(now, shared);
    }

    fn guessed_early(
        &mut self,
        now: Time,
        shared: &mut Shared,
        id: SegmentId,
        transcript: &Transcript,
    ) {
        self.discard_early(shared, id);
        let [segment] = &*self.speech.segments else {
            return;
        };
        let text = trimmed(&transcript.text);
        if segment.id != id
            || segment.ended.is_some()
            || self.speech.is_open()
            || shared.settings.own.detected
            || !shared.translating()
            || !has_words(text)
        {
            return;
        }
        let source = segment.recognizer.source.clone();
        let line = self.open(now, shared, &source, true);
        self.speech.early = Some((id, line));
        self.revise(shared, text.to_owned(), Arc::default(), true);
    }

    fn discard_early(&mut self, shared: &mut Shared, id: SegmentId) {
        if self
            .speech
            .early
            .take_if(|(segment, _)| *segment == id)
            .is_some()
        {
            self.withdraw_open(shared);
            self.discarded = true;
        }
    }

    fn contribute(&mut self, now: Time, shared: &mut Shared, id: SegmentId, words: Words) {
        let Words {
            transcript,
            upto,
            confirmed,
            joined,
        } = words;
        let Some(segment) = self.speech.segment(id) else {
            return;
        };
        if upto <= segment.known {
            return;
        }
        segment.hold = Hold::Released;
        segment.known = upto;
        let recognizer = segment.recognizer.clone();
        let (used, ended) = (segment.used, segment.ended);
        let adopts = confirmed
            && !self.speech.is_open()
            && self.speech.early.is_some_and(|(early, _)| early == id);
        if !adopts {
            self.discard_early(shared, id);
        }
        if self
            .speech
            .open
            .as_ref()
            .is_some_and(|open| open.stream.is_some() || open.recognizer != recognizer)
        {
            self.break_off(now, shared, &recognizer);
        }
        let raw = transcript.text.get(used..upto).unwrap_or_default();
        let text = trimmed(raw);
        if text.is_empty() {
            return;
        }
        if adopts {
            self.speech.early = None;
            if let Some(line) = self.open_line() {
                line.hidden = false;
            }
        } else if !self.speech.is_open() {
            self.open(now, shared, &recognizer.source, false);
        }
        let start = offset(&transcript.text, text);
        let heard = heard_languages(&recognizer.source, transcript);
        let part = Part {
            speech: SpeechId::Segment(id),
            text: text.to_owned(),
            heard: cut_languages(&heard, start, start + text.len()),
        };
        let local = is_local(&recognizer.provider);
        let open = self.speech.open.get_or_insert_with(|| Open {
            recognizer,
            stream: None,
            parts: Vec::new(),
            awaits: None,
            grace: None,
        });
        for part in &mut open.parts {
            if let SpeechId::Segment(segment) = part.speech
                && joined.contains(&segment)
            {
                part.text.clear();
                part.heard.clear();
            }
        }
        match open
            .parts
            .iter_mut()
            .rfind(|known| known.speech == part.speech)
        {
            Some(known) => *known = part,
            None => open.parts.push(part),
        }
        match ended {
            None => {
                open.awaits = Some((id, now.after(PATIENCE_MS)));
                open.grace = None;
            }
            Some(ended) => {
                open.awaits = open.awaits.filter(|(awaited, _)| *awaited != id);
                let until = if local { ended } else { now }.after(GRACE_MS);
                open.grace = Some(until).filter(|until| *until > now);
            }
        }
        self.compose(shared, adopts);
        self.settle(now, shared);
    }

    fn unit(
        &mut self,
        now: Time,
        shared: &mut Shared,
        speech: SpeechId,
        stream: u64,
        recognizer: Arc<Recognizer>,
        transcript: &Transcript,
    ) {
        self.speech.streamed = None;
        let merges = transcript.languages.is_empty() && transcript.speakers.is_empty();
        if self.speech.open.as_ref().is_some_and(|open| {
            !merges
                || open.recognizer != recognizer
                || open.stream.is_none_or(|(known, _)| known != stream)
        }) {
            self.break_off(now, shared, &recognizer);
        }
        let continues = self.speech.is_open();
        let mut text = &*transcript.text;
        if merges {
            let bare = without_loose_marks(text);
            if bare.len() < text.len() {
                text = if continues {
                    text.trim_start_matches(is_space)
                } else {
                    bare
                };
            }
        }
        if !continues {
            text = text.trim_start_matches(is_space);
        }
        if !merges {
            text = trimmed(text);
        }
        if trimmed(text).is_empty() {
            return;
        }
        if !continues {
            self.open(now, shared, &recognizer.source, false);
        }
        let start = offset(&transcript.text, text);
        let heard = heard_languages(&recognizer.source, transcript);
        let open = self.speech.open.get_or_insert_with(|| Open {
            recognizer,
            stream: Some((stream, now.after(PATIENCE_MS))),
            parts: Vec::new(),
            awaits: None,
            grace: None,
        });
        open.parts.push(Part {
            speech,
            text: text.to_owned(),
            heard: cut_languages(&heard, start, start + text.len()),
        });
        open.grace = merges.then(|| now.after(GRACE_MS));
        self.compose(shared, false);
        if merges {
            self.settle(now, shared);
        } else {
            self.commit(now, shared);
        }
    }

    fn compose(&mut self, shared: &mut Shared, only_the_end: bool) {
        let Some(open) = &self.speech.open else {
            return;
        };
        let streamed = open.stream.is_some();
        let unknown: Arc<str> = Arc::default();
        let mut text = String::new();
        let mut heard = Vec::new();
        let mut parts = open
            .parts
            .iter()
            .filter(|part| !part.text.is_empty())
            .peekable();
        while let Some(part) = parts.next() {
            let mut said = &*part.text;
            if streamed
                && said.ends_with(is_space)
                && parts.peek().is_none_or(|next| {
                    next.text.starts_with(is_space)
                        || without_loose_marks(&next.text).len() < next.text.len()
                })
            {
                said = said.trim_end_matches(is_space);
            }
            if needs_space(&text, said, streamed) {
                text.push(' ');
                add_language(&mut heard, 1, &unknown);
            }
            for run in cut_languages(&part.heard, 0, said.len()) {
                add_language(&mut heard, run.text.len(), &run.language);
            }
            text.push_str(said);
        }
        let heard = told_languages(heard, &open.recognizer.source);
        self.revise(shared, text, heard, only_the_end);
    }

    fn break_off(&mut self, now: Time, shared: &mut Shared, next: &Arc<Recognizer>) {
        let Some(open) = &mut self.speech.open else {
            return;
        };
        for segment in &mut self.speech.segments {
            if segment.recognizer == open.recognizer && segment.recognizer != *next {
                segment.hold = Hold::Released;
            }
        }
        self.commit(now, shared);
    }

    pub fn tick_speech(&mut self, now: Time, shared: &mut Shared) {
        let speech = &mut self.speech;
        speech.streamed = speech.streamed.filter(|until| *until > now);
        let mut gave_up = false;
        for segment in &mut speech.segments {
            if matches!(segment.hold, Hold::Until(until) if until <= now) {
                segment.hold = Hold::Released;
                gave_up = true;
            }
        }
        if gave_up && let Some((segment, _)) = speech.early {
            self.discard_early(shared, segment);
        }
        let speech = &mut self.speech;
        if let Some(open) = &mut speech.open {
            if open.stream.is_some_and(|(_, until)| until <= now) {
                return self.commit(now, shared);
            }
            if gave_up && open.stream.is_none() {
                open.grace = None;
            }
            open.grace = open.grace.filter(|until| *until > now);
            if open.awaits.take_if(|(_, until)| *until <= now).is_some() {
                open.grace = Some(now.after(GRACE_MS));
            }
        }
        self.settle(now, shared);
    }

    fn settle(&mut self, now: Time, shared: &mut Shared) {
        let Some(open) = &self.speech.open else {
            return;
        };
        let speaking = self
            .speech
            .segments
            .iter()
            .any(|segment| match open.stream {
                Some(_) => segment.hold == Hold::Speaking && segment.recognizer == open.recognizer,
                None => segment.hold != Hold::Released,
            });
        let waits = speaking || open.awaits.is_some();
        let ready = !waits && open.grace.is_none();
        if let Some(line) = self.open_line() {
            line.eager |= !waits;
        }
        self.ask_early(now, shared);
        if ready {
            self.commit(now, shared);
        }
    }

    fn commit(&mut self, now: Time, shared: &mut Shared) {
        self.compose(shared, false);
        self.ask_early(now, shared);
        self.speech.open = None;
        for segment in &mut self.speech.segments {
            if segment.used == 0 && segment.known > 0 {
                segment.ended = None;
            }
            segment.used = segment.known;
        }
        self.close(now, shared);
    }
}

fn offset(whole: &str, part: &str) -> usize {
    part.as_ptr() as usize - whole.as_ptr() as usize
}

pub fn is_local(provider: &str) -> bool {
    provider.starts_with("local_")
}
