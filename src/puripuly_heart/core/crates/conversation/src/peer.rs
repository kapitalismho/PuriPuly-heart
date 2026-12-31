use std::ops::Range;
use std::sync::Arc;

use puripuly_base::speech::{
    Boundary, LanguageRun, Original, Outcome, PEER_SHARING, Recognized, Recognizer, SegmentId,
    SourceLanguage, Speaker, SpeakerChange, SpeechId, Transcript,
};
use puripuly_base::{
    Channel, ContextEntry, Failure, Origin, Piece, Seen, Target, TargetState, Text, Time, Turn,
    TurnId, TurnPhase, Voice,
};
use puripuly_settings::language_info;

use crate::context::{ENTRIES, Memory, WINDOW_MS, Wanted, entries};
use crate::join::{Cut, Join, Meeting, expected_lines, join, preview_text};
use crate::machine::{
    Effect, GiveUp, Kind, Limits, Neighbours, Originals, Request, Shared, Ticket,
};
use crate::revision::Origins;
use crate::speakers::{Colors, Mark, Said, cut_said, groups, said};
use crate::speech::is_local;
use crate::text::{
    AUTO, add_language, cut_languages, has_words, heard_languages, is_space, told_languages,
    trimmed,
};

pub const LONGEST_TEXT: usize = 65_536;
const FIRST_PREVIEW_MS: u64 = 5_000;
const NEXT_PREVIEW_MS: u64 = 4_000;
const PIECE_ANSWER_MS: u64 = 30_000;
const PLAIN_ANSWER_MS: u64 = 60_000;
const PLAIN_WAIT_MS: u64 = 12_000;
const MOST_HEARINGS: usize = 2;
const MOST_ORIGINALS: usize = 32;
pub const CAPTION_MS: u64 = 8_000;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Hearing {
    speech: SpeechId,
    id: TurnId,
    recognizer: Arc<Recognizer>,
    started: Time,
    check: Option<Time>,
    text: Arc<str>,
    context: Option<Vec<Memory>>,
    checked: usize,
    previewed: usize,
    pending: Option<Arc<str>>,
    frozen: bool,
    shown: Option<Arc<Piece>>,
    drawn: bool,
    over: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Passage {
    pub id: TurnId,
    pub place: TurnId,
    pub after: Option<TurnId>,
    pub recognizer: Arc<Recognizer>,
    pub language: Option<Arc<str>>,
    pub text: String,
    pub heard: Vec<LanguageRun>,
    pub version: u32,
    pub accepted: u32,
    pub context: Option<Vec<Memory>>,
    pub started: Time,
    pub closed: Time,
    pub cut: Option<Cut>,
    pub absorbs: Vec<TurnId>,
    pub replaces: Vec<TurnId>,
    pub at: usize,
    pub told_at: Range<usize>,
    pub mark: Mark,
    pub voice: Voice,
    pub said: Vec<Said>,
    pub speaker: Option<Speaker>,
    pub continues: Option<(TurnId, Option<Speaker>)>,
    pub origins: Option<Origins>,
    pub needs: Vec<TurnId>,
    pub shown: Option<Arc<Piece>>,
    pub drawn: bool,
    pub unseen: bool,
    pub original: bool,
    pub whole: bool,
    pub over: bool,
    pub orphaned: bool,
    pub settled: bool,
    pub told: bool,
    pub outcome: Option<Arc<Turn>>,
    pub shared: Vec<u64>,
}

impl Room {
    fn guesses(&mut self, speech: SpeechId) -> bool {
        if let SpeechId::Unit { stream, number, .. } = speech {
            self.unit = self.unit.max(Some((stream, number)));
        }
        !self.direct && self.left.is_none_or(|left| !left.knew(speech))
    }

    fn accepts(&self, speech: SpeechId, voiced_to: Option<Time>) -> bool {
        match speech {
            SpeechId::Segment(_) => self.left.is_none_or(|left| !left.knew(speech)),
            SpeechId::Unit { .. } => {
                let later = |left: Left| voiced_to.is_some_and(|voiced| voiced > left.at);
                !self.direct && self.left.is_none_or(later)
            }
        }
    }
}

impl Left {
    fn knew(self, speech: SpeechId) -> bool {
        match speech {
            SpeechId::Segment(segment) => self.segment >= Some(segment.number),
            SpeechId::Unit { stream, number, .. } => self.unit >= Some((stream, number)),
        }
    }
}

struct Words<'a> {
    speech: SpeechId,
    recognizer: Arc<Recognizer>,
    transcript: &'a Transcript,
    hearing: Option<Hearing>,
    left: Option<Arc<Piece>>,
    cut: Option<Cut>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Step {
    Waiting,
    Asked { ticket: Ticket, until: Time },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Job {
    turn: TurnId,
    kind: Kind,
    version: u32,
    plain: bool,
    at: usize,
    source: Text,
    context: Arc<[ContextEntry]>,
    speaker: Option<Arc<str>>,
    neighbours: Neighbours,
    absorbs: Vec<TurnId>,
    since: Time,
    step: Step,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Peer {
    limits: Limits,
    hearings: Vec<Hearing>,
    frozen: Vec<SpeechId>,
    left: Vec<(SpeechId, Arc<Piece>)>,
    cuts: Vec<(SegmentId, Cut)>,
    pub passages: Vec<Passage>,
    pub last: Option<TurnId>,
    pub jobs: Vec<Job>,
    pub colors: Colors,
    pub revisable: crate::revision::Revisable,
    room: Room,
    originals: Originals,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Room {
    direct: bool,
    segment: Option<u64>,
    unit: Option<(u64, u64)>,
    left: Option<Left>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Left {
    segment: Option<u64>,
    unit: Option<(u64, u64)>,
    at: Time,
}

impl Peer {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            hearings: Vec::new(),
            frozen: Vec::new(),
            left: Vec::new(),
            cuts: Vec::new(),
            passages: Vec::new(),
            last: None,
            jobs: Vec::new(),
            colors: Colors::default(),
            revisable: Default::default(),
            room: Room::default(),
            originals: Originals::default(),
        }
    }

    pub fn wakes(&self) -> impl Iterator<Item = Time> {
        let checks = self.hearings.iter().filter_map(|hearing| hearing.check);
        let jobs = self.jobs.iter().filter_map(|job| match job.step {
            Step::Asked { until, .. } => Some(until),
            Step::Waiting => job.plain.then(|| job.since.after(PLAIN_WAIT_MS)),
        });
        checks.chain(jobs)
    }

    pub fn running(&self) -> usize {
        self.jobs.iter().filter(|job| job.asked()).count()
    }

    pub fn wants_early(&self, shared: &Shared, running: usize) -> bool {
        self.shown_early() < MOST_HEARINGS
            && self.running() < self.limits.pieces
            && shared.settings.captions
            && shared.has_room(running)
    }

    fn shown_early(&self) -> usize {
        let replaced = self.passages.iter().filter(|passage| {
            let early = passage.shown.as_ref().is_some_and(|piece| piece.preview);
            early && !passage.settled && is_local(&passage.recognizer.provider)
        });
        self.hearings.len() + replaced.count()
    }

    pub fn passage(&self, id: TurnId) -> Option<&Passage> {
        self.passages.iter().find(|passage| passage.id == id)
    }

    fn gone(&self, id: TurnId) -> bool {
        self.passage(id).is_some_and(|passage| {
            passage.origins.is_some()
                && (passage.orphaned
                    || passage.over
                    || passage.unseen
                    || !self.revisable.lives(id, &self.passages))
        })
    }

    pub fn forget_translations(&mut self, which: impl Fn(TurnId) -> bool) {
        let hearings = self
            .hearings
            .iter_mut()
            .filter_map(|hearing| hearing.context.as_mut());
        let passages = self
            .passages
            .iter_mut()
            .filter_map(|passage| passage.context.as_mut());
        for memory in hearings.chain(passages).flatten() {
            if which(memory.turn) {
                memory.entry.translations.clear();
            }
        }
    }

    pub fn recognized(&mut self, now: Time, shared: &mut Shared, heard: Recognized) {
        match heard {
            Recognized::Serving { .. } | Recognized::Interrupted { .. } => {}
            Recognized::Began { segment, .. } => self.room.segment = Some(segment.number),
            Recognized::Ended {
                segment,
                boundary,
                silence_ms,
                unfinished,
                length_ms,
                ..
            } => self.cuts.push((
                segment,
                Cut {
                    boundary,
                    silence_ms,
                    unfinished,
                    length_ms,
                },
            )),
            Recognized::Guess {
                speech,
                recognizer,
                transcript,
                at,
                ..
            } if self.room.guesses(speech) => {
                self.guessed(shared, speech, recognizer, &transcript.text, at)
            }
            Recognized::Guess { .. } => {}
            Recognized::Frozen { speech, .. } => {
                if let Some(hearing) = self
                    .hearings
                    .iter_mut()
                    .find(|known| known.speech == speech)
                {
                    hearing.frozen = true;
                    hearing.pending = None;
                    hearing.check = None;
                    let (id, shown) = (hearing.id, hearing.shown.is_some());
                    self.drop_previews(shared, id);
                    if shown {
                        shared.tell(Effect::PieceFrozen {
                            piece: id,
                            may_return: true,
                        });
                    }
                } else {
                    self.frozen.push(speech);
                }
            }
            Recognized::Closed {
                speech,
                recognizer,
                outcome,
                voiced_to,
                ..
            } => {
                let wanted = self.room.accepts(speech, voiced_to);
                let known = self
                    .cuts
                    .iter()
                    .position(|(segment, _)| speech == SpeechId::Segment(*segment));
                let cut = known.map(|index| self.cuts.remove(index).1);
                let hearing = self
                    .hearings
                    .iter()
                    .position(|known| known.speech == speech);
                let hearing = hearing.map(|index| self.hearings.remove(index));
                self.frozen.retain(|known| *known != speech);
                let left = self.left_by(speech);
                self.left.retain(|(known, _)| *known != speech);
                match outcome {
                    Outcome::Final(transcript) | Outcome::Partial(transcript, _)
                        if wanted
                            && has_words(&transcript.text)
                            && letters(&transcript.text) <= LONGEST_TEXT =>
                    {
                        let words = Words {
                            speech,
                            recognizer,
                            transcript: &transcript,
                            hearing,
                            left,
                            cut,
                        };
                        self.closed(now, shared, words);
                    }
                    _ => {
                        if let Some(hearing) = hearing {
                            self.retire(shared, &hearing);
                            if let Some(left) = left {
                                shared.tell(Effect::PieceGone(left.id));
                            }
                        }
                    }
                }
            }
            Recognized::Speakers(SpeakerChange::Merged { from, into }) => {
                self.colors.merge(&from, &into);
            }
            Recognized::Speakers(SpeakerChange::Revised { speech, speakers }) => {
                self.speakers_revised(now, shared, speech, &speakers);
            }
        }
    }

    pub fn route(&mut self, direct: bool) {
        self.room.direct = direct;
        self.last = None;
    }

    pub fn leave_room(&mut self, now: Time, shared: &mut Shared) {
        self.room.left = Some(Left {
            segment: self.room.segment,
            unit: self.room.unit,
            at: now,
        });
        self.cancel(shared);
        shared.context.clear_peer();
    }

    pub fn original(&mut self, now: Time, shared: &mut Shared, original: &Original) {
        if !has_words(&original.text) || letters(&original.text) > LONGEST_TEXT {
            return;
        }
        let peer = &shared.settings.peer;
        let recognizer = Recognizer {
            provider: PEER_SHARING.into(),
            revision: 0,
            source: if peer.detected {
                SourceLanguage::Detected {
                    expected: Arc::default(),
                }
            } else {
                SourceLanguage::Fixed(peer.source.clone())
            },
        };
        let speaker = Speaker {
            service: PEER_SHARING.into(),
            scope: original.run.clone(),
            label: format!("peer {}", original.speaker).into(),
        };
        let text = &*original.text;
        let transcript = Transcript {
            text: original.text.clone(),
            ..Transcript::default()
        };
        let heard = heard_languages(&recognizer.source, &transcript);
        let id = shared.next_turn();
        let passage = Passage {
            id,
            place: id,
            after: None,
            recognizer: Arc::new(recognizer),
            language: None,
            text: text.to_owned(),
            heard: cut_languages(&heard, 0, text.len()),
            version: 0,
            accepted: 0,
            context: None,
            started: now,
            closed: now,
            cut: original.at_pause.then_some(Cut {
                boundary: Boundary::Pause,
                silence_ms: 0,
                unfinished: true,
                length_ms: 0,
            }),
            absorbs: Vec::new(),
            replaces: Vec::new(),
            at: 0,
            told_at: 0..0,
            voice: Voice::Known {
                speaker: speaker.clone(),
                color: original.color,
            },
            said: vec![Said {
                length: text.len(),
                speaker: Some(speaker.clone()),
            }],
            mark: Mark::Known(speaker.clone()),
            speaker: Some(speaker),
            continues: None,
            origins: None,
            needs: Vec::new(),
            original: false,
            shown: None,
            drawn: true,
            unseen: false,
            whole: false,
            over: false,
            orphaned: false,
            settled: false,
            told: false,
            outcome: None,
            shared: vec![original.id],
        };
        self.admit(now, shared, passage, |_| original.gap_ms, None);
    }

    pub fn tell_originals(&mut self, shared: &mut Shared) {
        let jobs = self.jobs.iter().filter(|job| job.speaker.is_some());
        let waiting = jobs.clone().filter(|job| !job.asked()).count();
        let originals = Originals {
            busy: jobs.count() > 0,
            full: waiting >= MOST_ORIGINALS || self.originals.full && waiting > 0,
        };
        if self.originals != originals {
            self.originals = originals;
            shared.tell(Effect::Originals(originals));
        }
    }

    fn guessed(
        &mut self,
        shared: &mut Shared,
        speech: SpeechId,
        recognizer: Arc<Recognizer>,
        text: &Arc<str>,
        at: Time,
    ) {
        let local = is_local(&recognizer.provider);
        if letters(text) > LONGEST_TEXT
            || !local && !(is_cloud(&recognizer.provider) && shared.translating())
        {
            return;
        }
        if let Some(index) = self
            .hearings
            .iter()
            .position(|known| known.speech == speech)
        {
            let hearing = &mut self.hearings[index];
            if hearing.frozen || local {
                return;
            }
            if !trimmed(text).is_empty() {
                hearing.text = text.clone();
            } else if &*recognizer.provider != "qwen_audio" {
                hearing.text = Arc::default();
                hearing.pending = None;
                let id = hearing.id;
                self.drop_previews(shared, id);
            }
            return;
        }
        if trimmed(text).is_empty()
            || self.shown_early() >= MOST_HEARINGS
            || self.frozen.contains(&speech)
            || local && !self.early_told(shared)
        {
            return;
        }
        let pending = local.then(|| preview_text(text).into());
        let left = self.left_by(speech);
        self.hearings.push(Hearing {
            speech,
            id: left.map_or_else(|| shared.next_turn(), |piece| piece.id),
            recognizer,
            started: at,
            check: (!local).then(|| at.after(FIRST_PREVIEW_MS)),
            text: text.clone(),
            context: None,
            checked: 0,
            previewed: 0,
            pending,
            frozen: false,
            shown: None,
            drawn: false,
            over: false,
        });
    }

    fn left_by(&self, speech: SpeechId) -> Option<Arc<Piece>> {
        let mut left = self.left.iter();
        left.find(|(known, _)| *known == speech)
            .map(|(_, piece)| piece.clone())
    }

    fn early_told(&self, shared: &Shared) -> bool {
        self.wants_early(shared, self.running())
    }

    fn drop_previews(&mut self, shared: &mut Shared, id: TurnId) {
        self.drop_jobs(shared, |job| job.turn == id && job.kind == Kind::Preview);
    }

    pub fn drop_jobs(&mut self, shared: &mut Shared, which: impl Fn(&Job) -> bool) {
        self.jobs.retain(|job| {
            let dropped = which(job);
            if dropped && let Step::Asked { ticket, .. } = job.step {
                shared.tell(Effect::StopTranslation(ticket));
            }
            !dropped
        });
    }

    fn retire(&mut self, shared: &mut Shared, hearing: &Hearing) {
        self.drop_previews(shared, hearing.id);
        if hearing.shown.is_some() {
            shared.tell(Effect::PieceGone(hearing.id));
        }
    }

    fn check_previews(&mut self, now: Time, shared: &mut Shared) {
        for index in 0..self.hearings.len() {
            let hearing = &mut self.hearings[index];
            if let Some(check) = hearing.check
                && check <= now
            {
                hearing.check = Some(now.after(NEXT_PREVIEW_MS));
                if shared.translating() {
                    let text = preview_text(&hearing.text);
                    let length = letters(&hearing.text);
                    if length > hearing.checked && letters(text) > hearing.previewed {
                        hearing.pending = Some(text.into());
                        hearing.checked = length;
                        hearing.previewed = letters(text);
                    }
                }
            }
            let hearing = &mut self.hearings[index];
            let busy = self
                .jobs
                .iter()
                .any(|job| job.turn == hearing.id && job.kind == Kind::Preview);
            if busy || !shared.translating() {
                continue;
            }
            let Some(text) = hearing.pending.take() else {
                continue;
            };
            let language = spoken_in(shared, None);
            let (id, kind) = (hearing.id, Kind::Preview);
            freeze(
                now,
                shared,
                &mut hearing.context,
                id,
                language.clone(),
                kind,
            );
            let job = Job {
                turn: hearing.id,
                kind: Kind::Preview,
                version: 0,
                plain: false,
                at: 0,
                source: Text {
                    text,
                    language: language.unwrap_or_else(|| AUTO.into()),
                },
                context: entries(hearing.context.as_deref().unwrap_or_default()),
                speaker: None,
                neighbours: Neighbours::default(),
                absorbs: Vec::new(),
                since: now,
                step: Step::Waiting,
            };
            self.jobs.push(job);
        }
    }

    fn closed(&mut self, now: Time, shared: &mut Shared, words: Words) {
        let Words {
            speech,
            recognizer,
            transcript,
            hearing,
            mut left,
            cut,
        } = words;
        let text = &*transcript.text;
        let native = !transcript.speakers.is_empty();
        let revisable = native && is_revisable(&recognizer.provider);
        let joins = revisable || is_cloud(&recognizer.provider) && shared.translating();
        let mut said = said(transcript);
        if native && said.is_empty() {
            said = vec![Said {
                length: 0,
                speaker: None,
            }];
        }
        let found = groups(text, &transcript.languages, &said, joins);
        let mut first = None;
        if joins || is_local(&recognizer.provider) {
            first = left.as_ref().map(|piece| piece.id);
        } else if let Some(left) = left.take() {
            shared.tell(Effect::PieceGone(left.id));
        }
        let mut meeting = None;
        if let Some(hearing) = hearing {
            self.drop_previews(shared, hearing.id);
            if joins || is_local(&recognizer.provider) {
                first = Some(hearing.id);
                if !joins && hearing.shown.is_some() {
                    shared.tell(Effect::PieceFrozen {
                        piece: hearing.id,
                        may_return: false,
                    });
                }
                meeting = Some(hearing);
            } else {
                self.retire(shared, &hearing);
            }
        }
        if revisable {
            self.revisable.commit(speech, text.len(), &said);
        }
        let heard = heard_languages(&recognizer.source, transcript);
        let place = first.unwrap_or_else(|| shared.next_turn());
        let neighbours: Arc<[Text]> = if joins || found.len() == 1 {
            Arc::default()
        } else {
            let part = |group: &crate::speakers::Group| Text {
                text: text[group.start..group.end].into(),
                language: group.language.clone().unwrap_or_default(),
            };
            found.iter().map(part).collect()
        };
        let mut family = None;
        let mut plain = Vec::new();
        for (index, group) in found.iter().enumerate() {
            let said = if native {
                cut_said(&said, group.start, group.end)
            } else {
                Vec::new()
            };
            let words = &text[group.start..group.end];
            let mark = if native {
                Mark::of(words, &said)
            } else {
                Mark::Undivided
            };
            let early = meeting.take();
            let started = early.as_ref().map(|early| early.started);
            let (context, shown, drawn, over) = early.map_or((None, None, true, false), |early| {
                (early.context, early.shown, early.drawn, early.over)
            });
            let shown = shown.or_else(|| left.take());
            let passage = Passage {
                id: if index == 0 {
                    place
                } else {
                    shared.next_turn()
                },
                place,
                after: None,
                recognizer: recognizer.clone(),
                language: group.language.clone(),
                text: words.to_owned(),
                heard: cut_languages(&heard, group.start, group.end),
                version: 0,
                accepted: 0,
                context,
                started: started.unwrap_or(now),
                closed: now,
                cut,
                absorbs: Vec::new(),
                replaces: Vec::new(),
                at: 0,
                told_at: 0..0,
                voice: self.colors.voice(&mark, false),
                speaker: mark.speaker().cloned(),
                mark,
                said,
                continues: None,
                origins: revisable.then(|| Origins::new(speech, group.start, group.end)),
                needs: Vec::new(),
                original: !joins && shown.is_none(),
                shown,
                drawn,
                unseen: false,
                whole: false,
                over,
                orphaned: false,
                settled: false,
                told: false,
                outcome: None,
                shared: Vec::new(),
            };
            if joins {
                let gap = |last: &Passage| Some(started?.since(last.closed));
                family = self.admit(now, shared, passage, gap, family);
            } else {
                let neighbours = Neighbours {
                    parts: neighbours.clone(),
                    index,
                };
                plain.extend(self.admit_plain(now, shared, passage, neighbours));
            }
        }
        for (id, source) in plain {
            shared.context.remember(now, id, "peer", &source);
        }
    }

    fn admit_plain(
        &mut self,
        now: Time,
        shared: &mut Shared,
        mut passage: Passage,
        neighbours: Neighbours,
    ) -> Option<(TurnId, Text)> {
        self.last = None;
        let id = passage.id;
        let text: Arc<str> = passage.text.as_str().into();
        let language = spoken_in(shared, passage.language.as_deref());
        passage.outcome =
            Some(passage.turn(shared, &text, TurnPhase::Closed, TargetState::Pending));
        self.passages.push(passage);
        self.publish(shared);
        let Some(language) = language.filter(|_| shared.translating()) else {
            self.accept(
                shared,
                Answer {
                    turn: id,
                    version: 0,
                    at: 0,
                    text,
                    absorbs: Vec::new(),
                    phase: TurnPhase::Complete,
                    state: TargetState::SourceOnly,
                },
            );
            return None;
        };
        let context = entries(&context_for(now, shared, id, &language, ENTRIES));
        let source = Text { text, language };
        self.jobs.push(Job {
            turn: id,
            kind: Kind::Final,
            version: 0,
            plain: true,
            at: 0,
            source: source.clone(),
            context,
            speaker: None,
            neighbours,
            absorbs: Vec::new(),
            since: now,
            step: Step::Waiting,
        });
        Some((id, source))
    }

    fn admit(
        &mut self,
        now: Time,
        shared: &mut Shared,
        mut next: Passage,
        gap: impl Fn(&Passage) -> Option<u64>,
        mut family: Option<u64>,
    ) -> Option<u64> {
        let mut kind = Kind::Final;
        let last = self.last.filter(|id| {
            self.passage(*id)
                .is_some_and(|last| last.recognizer == next.recognizer)
        });
        if let Some(last) = last {
            let gap = self.passage(last).and_then(gap);
            match self.meet(shared, last, &next, gap) {
                Join::Merge => {
                    let index = self.passages.iter().position(|known| known.id == last);
                    if let Some(index) = index {
                        let speaker = self.speaker_of(last);
                        let mut last = self.passages.remove(index);
                        last.absorb(next, speaker);
                        next = last;
                        family = self.revisable.of(next.id);
                        kind = Kind::Repair;
                    }
                }
                Join::Continue => {
                    let before = self.speaker_of(last);
                    if let Some(context) = self.continued_context(now, shared, last, &next) {
                        kind = Kind::Continuation;
                        next.context = Some(context);
                        if next.origins.is_some() {
                            next.continues = Some((last, before));
                        } else {
                            next.speaker = before.or(next.speaker);
                        }
                    }
                }
                Join::Apart => {}
            }
        }
        let id = next.id;
        next.closed = now;
        next.version += 1;
        next.needs.clear();
        next.orphaned = false;
        next.unseen = false;
        if next.origins.is_some() {
            if kind != Kind::Repair {
                next.at = self.revisable.end(family, &self.passages);
            }
            let translating = shared.settings.translating;
            family = Some(self.revisable.join(family, id, translating));
        }
        self.last = Some(id);
        self.forget_translations(|turn| turn == id);
        next.freeze_context(now, shared, kind);
        let language = spoken_in(shared, next.language.as_deref()).or(next.language.clone());
        shared
            .context
            .put(next.memory(language.unwrap_or_default()));
        self.passages.push(next);
        self.ask(now, shared, id, kind, false);
        family
    }

    fn meet(&self, shared: &Shared, last: TurnId, next: &Passage, gap: Option<u64>) -> Join {
        let Some(last) = self.passage(last) else {
            return Join::Apart;
        };
        let native = !last.said.is_empty() || !next.said.is_empty();
        let speakers = !native
            || last.language == next.language
                && last.mark.joins(&next.mark)
                && last.scope().zip(next.scope()).is_none_or(|(a, b)| a == b)
                && self
                    .speaker_of(last.id)
                    .zip(next.speaker.clone())
                    .is_none_or(|(before, after)| before == after);
        let revisable = next.origins.is_none()
            || last.origins.is_some()
                && shared.translating()
                && self.revisable.lives(last.id, &self.passages);
        let family = self.revisable.members(last.id);
        let before = self
            .passages
            .iter()
            .filter(|passage| passage.id == last.id || family.contains(&passage.id))
            .map(|passage| letters(&passage.text))
            .sum::<usize>();
        let length = before + 1 + letters(&next.text);
        if !speakers || !revisable || length > LONGEST_TEXT {
            return Join::Apart;
        }
        let configured = &shared.settings.peer.source;
        let language = last.language.as_ref().unwrap_or(configured);
        join(&Meeting {
            before: &last.text,
            after: &next.text,
            language,
            gap_ms: gap,
            lines: expected_lines(
                [&last.text, separator(&last.text, &next.text), &next.text],
                language,
                &target(shared),
                shared.settings.caption_scale_percent,
            ),
            cut: last
                .cut
                .filter(|_| &*last.recognizer.provider != "gemini_transcribe"),
        })
    }

    fn continued_context(
        &self,
        now: Time,
        shared: &Shared,
        last: TurnId,
        next: &Passage,
    ) -> Option<Vec<Memory>> {
        let last = self.passage(last)?;
        let language = spoken_in(shared, next.language.as_deref());
        let language = language.unwrap_or_else(|| shared.settings.peer.source.clone());
        let mut context = context_for(now, shared, next.id, &language, ENTRIES);
        let latest = context
            .iter()
            .rposition(|memory| memory.entry.channel == Channel::Peer);
        let index = match latest {
            Some(index) => index,
            None => {
                let all = context_for(now, shared, next.id, &language, usize::MAX);
                let latest = all
                    .into_iter()
                    .rfind(|memory| memory.entry.channel == Channel::Peer)?;
                *context.first_mut()? = latest;
                0
            }
        };
        let memory = &mut context[index];
        if memory.turn != last.id || memory.version != last.version {
            return None;
        }
        if !last.whole {
            memory.entry.translations.clear();
        }
        Some(context)
    }

    pub fn ask(&mut self, now: Time, shared: &mut Shared, id: TurnId, kind: Kind, corrects: bool) {
        let Some(passage) = self.passage(id) else {
            return;
        };
        let (version, at, absorbs) = (passage.version, passage.at, passage.absorbs.clone());
        let text: Arc<str> = passage.text.as_str().into();
        let context = entries(passage.context.as_deref().unwrap_or_default());
        let speaker = passage.sharer().cloned();
        let language = spoken_in(shared, passage.language.as_deref());
        let translating = shared.translating() && (!corrects || self.revisable.is_translated(id));
        if passage.origins.is_some() {
            self.drop_jobs(shared, |job| job.turn == id);
        }
        let Some(language) = language.filter(|_| translating) else {
            self.accept(
                shared,
                Answer {
                    turn: id,
                    version,
                    at,
                    text,
                    absorbs,
                    phase: TurnPhase::Complete,
                    state: TargetState::SourceOnly,
                },
            );
            return;
        };
        self.jobs.push(Job {
            turn: id,
            kind,
            version,
            plain: false,
            at,
            source: Text { text, language },
            context,
            speaker,
            neighbours: Neighbours::default(),
            absorbs,
            since: now,
            step: Step::Waiting,
        });
    }

    pub fn answered(
        &mut self,
        shared: &mut Shared,
        ticket: Ticket,
        result: Result<Arc<str>, Failure>,
    ) {
        let asked =
            |job: &Job| matches!(job.step, Step::Asked { ticket: asked, .. } if asked == ticket);
        let Some(index) = self.jobs.iter().position(asked) else {
            return;
        };
        let job = self.jobs.remove(index);
        if job.kind == Kind::Preview {
            return self.previewed(shared, job, result);
        }
        let (phase, state) = match result {
            Ok(text) => (TurnPhase::Complete, TargetState::Ready(text)),
            Err(failure) => {
                shared.tell(Effect::Failed {
                    channel: Channel::Peer,
                    turn: job.turn,
                    failure,
                });
                (TurnPhase::Failed, TargetState::Failed)
            }
        };
        self.accept(shared, job.answer(phase, state));
    }

    fn previewed(&mut self, shared: &mut Shared, job: Job, result: Result<Arc<str>, Failure>) {
        let Some(hearing) = self.hearings.iter_mut().find(|known| known.id == job.turn) else {
            return;
        };
        let local = is_local(&hearing.recognizer.provider);
        match result {
            Ok(_) if local && !shared.translating() => {}
            Ok(translation) => {
                let tracked =
                    is_revisable(&hearing.recognizer.provider) && shared.settings.peer_speakers;
                if hearing.over && tracked {
                    return;
                }
                hearing.over = false;
                let voice = if shared.settings.peer_speakers {
                    Voice::Unclear
                } else {
                    Voice::Undivided
                };
                let piece = Arc::new(Piece {
                    id: job.turn,
                    place: job.turn,
                    source: Text {
                        text: job.source.text,
                        language: told_in(shared, None),
                    },
                    heard: Arc::default(),
                    target: target(shared),
                    translation: Some(translation),
                    preview: true,
                    as_original: false,
                    needs: Vec::new(),
                    absorbs: Vec::new(),
                    voice,
                });
                hearing.shown = Some(piece.clone());
                hearing.drawn = shared.settings.captions;
                self.left.retain(|(_, piece)| piece.id != job.turn);
                shared.tell(Effect::Piece(piece));
            }
            Err(failure) if !local => {
                shared.tell(Effect::Failed {
                    channel: Channel::Peer,
                    turn: job.turn,
                    failure,
                });
            }
            Err(_) => {}
        }
    }

    fn accept(&mut self, shared: &mut Shared, answer: Answer) {
        let Answer {
            turn,
            version,
            at,
            text,
            absorbs,
            phase,
            state,
        } = answer;
        let gone = self.gone(turn);
        let Some(passage) = self.passages.iter_mut().find(|passage| passage.id == turn) else {
            return;
        };
        if version < passage.accepted {
            return;
        }
        passage.settled = true;
        let target = target(shared);
        let translation = match &state {
            TargetState::Ready(text) => Some(text.clone()),
            _ => None,
        };
        if version == passage.version
            && let Some(translation) = &translation
        {
            let translation = Text {
                text: translation.clone(),
                language: target.clone(),
            };
            shared.context.translated(turn, version, translation);
        }
        passage.accepted = version;
        passage.whole = false;
        if let Some(translation) = &translation
            && !passage.shared.is_empty()
        {
            let originals = passage.shared.clone();
            shared.tell(Effect::OriginalsTranslated(originals, translation.clone()));
        }
        let mut id = turn;
        if state == TargetState::Cancelled && passage.shown.take_if(|piece| piece.preview).is_some()
        {
            shared.tell(Effect::PieceGone(turn));
            passage.original = true;
            id = shared.next_turn();
        }
        let told = passage.turn(shared, &text, phase, state);
        let piece = Arc::new(Piece {
            id,
            place: passage.place,
            source: Text {
                text: text.clone(),
                language: told.source.language.clone(),
            },
            heard: passage.heard_in(&text, 0, text.len()),
            target,
            translation: translation.clone(),
            preview: false,
            as_original: passage.original && translation.is_none(),
            absorbs,
            needs: passage.needs.clone(),
            voice: passage.voice.clone(),
        });
        if !gone {
            passage.over = false;
            passage.shown = Some(piece.clone());
            passage.drawn = shared.settings.captions;
        }
        passage.outcome = Some(told);
        passage.told_at = at..at + text.len();
        if !gone {
            for id in &piece.absorbs {
                if self.revisable.over(*id) {
                    let others = self.passages.iter_mut().filter(|other| other.id != turn);
                    for other in others {
                        other.orphaned |= other.needs.contains(id);
                    }
                }
            }
            shared.tell(Effect::Piece(piece));
        }
        self.publish(shared);
    }

    pub fn publish(&mut self, shared: &mut Shared) {
        let mut settled = true;
        let mut corrected = None;
        for passage in &mut self.passages {
            let opens = !passage.told && !passage.settled;
            let family = self.revisable.of(passage.id);
            if passage.accepted < passage.version {
                corrected = family;
            }
            let held = family.is_some() && family == corrected;
            if (settled && !held || opens)
                && let Some(turn) = passage.outcome.take()
            {
                self.revisable.told(passage);
                for replaced in passage.replaces.drain(..) {
                    shared.tell(Effect::Withdrawn(replaced));
                }
                shared.tell(Effect::Turn(turn));
                passage.told = true;
            }
            settled &= passage.settled && passage.replaces.is_empty() && passage.outcome.is_none();
            if !settled && !passage.told {
                break;
            }
        }
    }

    pub fn seen(&mut self, shared: &mut Shared, piece: TurnId, seen: Seen) {
        if seen == Seen::Over {
            self.revisable.over(piece);
        }
        let left = self.left.iter().position(|(_, left)| left.id == piece);
        let mut hearings = self.hearings.iter_mut();
        if let Some(hearing) = hearings.find(|hearing| hearing.id == piece) {
            if left.is_none() {
                hearing.over = seen == Seen::Over;
            } else if seen == Seen::Over {
                hearing.id = shared.next_turn();
                for job in self.jobs.iter_mut().filter(|job| job.turn == piece) {
                    job.turn = hearing.id;
                }
            }
        }
        if let Some(index) = left.filter(|_| seen == Seen::Over) {
            self.left.swap_remove(index);
        }
        for passage in &mut self.passages {
            if passage.id == piece {
                let shown = passage.shown.as_ref();
                let shown = shown.and_then(|piece| piece.translation.as_ref());
                passage.whole = matches!(&seen, Seen::Whole(text) if Some(text) == shown);
                passage.over = seen == Seen::Over;
            } else if seen == Seen::Over && passage.needs.contains(&piece) {
                passage.orphaned = true;
            }
        }
    }

    pub fn service_replaced(&mut self, shared: &mut Shared) {
        let available = shared.service.is_some();
        let jobs = std::mem::take(&mut self.jobs);
        for mut job in jobs {
            let asked = job.asked();
            if let Step::Asked { ticket, .. } = job.step {
                shared.tell(Effect::StopTranslation(ticket));
            }
            if job.kind == Kind::Preview {
                continue;
            } else if asked && job.plain {
                self.end_plain(shared, &job, TurnPhase::Cancelled, TargetState::Cancelled);
            } else if available {
                job.step = Step::Waiting;
                self.jobs.push(job);
            } else {
                self.accept(
                    shared,
                    job.answer(TurnPhase::Complete, TargetState::SourceOnly),
                );
            }
        }
    }

    fn end_plain(&mut self, shared: &mut Shared, job: &Job, phase: TurnPhase, state: TargetState) {
        if let Some(passage) = self.passages.iter_mut().find(|known| known.id == job.turn) {
            passage.settled = true;
            passage.outcome = Some(passage.turn(shared, &job.source.text, phase, state));
            self.publish(shared);
        }
    }

    pub fn start_over(&mut self, shared: &mut Shared) {
        let cuts = std::mem::take(&mut self.cuts);
        let mut left = std::mem::take(&mut self.left);
        for hearing in self.hearings.iter_mut().filter(|hearing| !hearing.over) {
            left.extend(hearing.shown.take().map(|piece| (hearing.speech, piece)));
        }
        self.cancel(shared);
        self.cuts = cuts;
        self.left = left;
    }

    pub fn cancel(&mut self, shared: &mut Shared) {
        shared.tell(Effect::PiecesStopped);
        let jobs = std::mem::take(&mut self.jobs);
        let repairs = jobs.iter().filter(|job| job.kind == Kind::Repair);
        let repaired: Vec<TurnId> = repairs.map(Job::turn).collect();
        let passages = std::mem::take(&mut self.passages);
        self.passages = self.revisable.break_off(shared, &repaired, passages);
        for job in jobs {
            if let Step::Asked { ticket, .. } = job.step {
                shared.tell(Effect::StopTranslation(ticket));
            }
            if job.plain {
                self.accept(
                    shared,
                    job.answer(TurnPhase::Cancelled, TargetState::Cancelled),
                );
            }
        }
        for passage in &mut self.passages {
            passage.settled = true;
            passage.accepted = passage.version;
            if passage.outcome.is_none() {
                passage.replaces.clear();
            }
        }
        self.publish(shared);
        *self = Self {
            colors: std::mem::take(&mut self.colors),
            room: self.room,
            originals: self.originals,
            ..Self::new(self.limits)
        };
    }

    pub fn end_overdue(&mut self, now: Time, shared: &mut Shared) {
        while let Some(index) = self
            .jobs
            .iter()
            .position(|job| matches!(job.step, Step::Asked { until, .. } if until <= now))
        {
            let job = self.jobs.remove(index);
            if let Step::Asked { ticket, .. } = job.step {
                shared.tell(Effect::StopTranslation(ticket));
            }
            if job.plain {
                shared.tell(Effect::GaveUp {
                    channel: Channel::Peer,
                    turn: job.turn,
                    reason: GiveUp::NoAnswer,
                });
                self.accept(shared, job.answer(TurnPhase::Failed, TargetState::Failed));
            } else if job.kind != Kind::Preview {
                self.accept(shared, job.answer(TurnPhase::Expired, TargetState::Expired));
            }
        }
    }

    pub fn advance(&mut self, now: Time, shared: &mut Shared) {
        self.check_previews(now, shared);
        while let Some(job) = self.overdue(now) {
            self.give_up(shared, job, TurnPhase::Expired, GiveUp::WaitedTooLong);
        }
        self.start(now, shared);
        while let Some(job) = self.overflowing() {
            self.give_up(shared, job, TurnPhase::Failed, GiveUp::Overloaded);
        }
        let (last, jobs, revisable) = (self.last, &self.jobs, &self.revisable);
        self.passages.retain(|passage| {
            !passage.settled
                || passage.outcome.is_some()
                || last == Some(passage.id)
                || revisable.of(passage.id).is_some()
                || jobs.iter().any(|job| job.turn == passage.id)
        });
    }

    fn start(&mut self, now: Time, shared: &mut Shared) {
        let limit = shared.settings.concurrency;
        let count = |jobs: &[Job], plain: bool| {
            jobs.iter()
                .filter(|job| job.asked() && job.plain == plain)
                .count()
        };
        let mut plain = count(&self.jobs, true);
        let mut pieces = count(&self.jobs, false);
        for job in &mut self.jobs {
            let (running, limit) = if job.plain {
                (&mut plain, limit)
            } else {
                (&mut pieces, self.limits.pieces)
            };
            if job.asked() || *running >= limit {
                continue;
            }
            *running += 1;
            let ticket = shared.next_ticket();
            let patience = if job.plain {
                PLAIN_ANSWER_MS
            } else {
                PIECE_ANSWER_MS
            };
            job.step = Step::Asked {
                ticket,
                until: now.after(patience),
            };
            shared.tell(Effect::Translate(Request {
                ticket,
                turn: job.turn,
                channel: Channel::Peer,
                kind: job.kind,
                early: job.kind == Kind::Preview,
                source: job.source.clone(),
                target: target(shared),
                context: job.context.clone(),
                speaker: job.speaker.clone(),
                prompt: shared.settings.prompt.clone(),
                neighbours: job.neighbours.clone(),
            }));
        }
    }

    fn untouched(&self) -> Vec<TurnId> {
        let place = |id: TurnId| self.passage(id).map(|passage| passage.place);
        let mut places: Vec<TurnId> = Vec::new();
        for job in self.jobs.iter().filter(|job| job.plain) {
            places.extend(place(job.turn).filter(|place| !places.contains(place)));
        }
        let started = |place: &TurnId| {
            self.jobs
                .iter()
                .any(|job| job.asked() && self.passage(job.turn).is_some_and(|p| p.place == *place))
                || self
                    .passages
                    .iter()
                    .any(|passage| passage.place == *place && passage.settled)
        };
        places.retain(|place| !started(place));
        places
    }

    fn first_job_of(&self, place: TurnId) -> Option<usize> {
        self.jobs.iter().position(|job| {
            job.plain
                && self
                    .passage(job.turn)
                    .is_some_and(|passage| passage.place == place)
        })
    }

    fn overdue(&mut self, now: Time) -> Option<TurnId> {
        self.untouched().into_iter().find(|place| {
            self.first_job_of(*place)
                .is_some_and(|index| self.jobs[index].since.after(PLAIN_WAIT_MS) <= now)
        })
    }

    fn overflowing(&self) -> Option<TurnId> {
        let untouched = self.untouched();
        (untouched.len() > self.limits.waiting).then(|| untouched[0])
    }

    fn give_up(&mut self, shared: &mut Shared, place: TurnId, phase: TurnPhase, reason: GiveUp) {
        while let Some(index) = self.first_job_of(place) {
            let job = self.jobs.remove(index);
            shared.tell(Effect::GaveUp {
                channel: Channel::Peer,
                turn: job.turn,
                reason,
            });
            self.accept(shared, job.answer(phase, TargetState::SourceOnly));
        }
    }

    fn speaker_of(&self, id: TurnId) -> Option<Speaker> {
        let mut passage = self.passage(id)?;
        let mut fallback = None;
        for _ in 0..ENTRIES * 8 {
            if passage.speaker.is_some() {
                return passage.speaker.clone();
            }
            let Some((before, speaker)) = &passage.continues else {
                return fallback;
            };
            if fallback.is_none() {
                fallback.clone_from(speaker);
            }
            match self.passage(*before) {
                Some(before) => passage = before,
                None => return fallback,
            }
        }
        fallback
    }
}

struct Answer {
    turn: TurnId,
    version: u32,
    at: usize,
    text: Arc<str>,
    absorbs: Vec<TurnId>,
    phase: TurnPhase,
    state: TargetState,
}

impl Job {
    pub fn turn(&self) -> TurnId {
        self.turn
    }

    fn asked(&self) -> bool {
        matches!(self.step, Step::Asked { .. })
    }

    fn answer(self, phase: TurnPhase, state: TargetState) -> Answer {
        Answer {
            turn: self.turn,
            version: self.version,
            at: self.at,
            text: self.source.text,
            absorbs: self.absorbs,
            phase,
            state,
        }
    }
}

impl Passage {
    pub fn memory(&self, language: Arc<str>) -> Memory {
        Memory {
            turn: self.id,
            version: self.version,
            entry: ContextEntry {
                channel: Channel::Peer,
                origin: self.sharer().cloned().unwrap_or_else(|| "peer".into()),
                source: Text {
                    text: self.text.as_str().into(),
                    language,
                },
                translations: Vec::new(),
                at: self.closed,
            },
        }
    }

    fn sharer(&self) -> Option<&Arc<str>> {
        let speaker = self.speaker.as_ref()?;
        (*speaker.service == *PEER_SHARING).then_some(&speaker.label)
    }

    pub fn freeze_context(&mut self, now: Time, shared: &Shared, kind: Kind) {
        let language = spoken_in(shared, self.language.as_deref());
        freeze(now, shared, &mut self.context, self.id, language, kind);
    }

    fn scope(&self) -> Option<&Arc<str>> {
        let mut speakers = self.said.iter().filter_map(|said| said.speaker.as_ref());
        speakers.next().map(|speaker| &speaker.scope)
    }

    fn absorb(&mut self, next: Self, speaker: Option<Speaker>) {
        let between = separator(&self.text, &next.text);
        if self.mark != Mark::Undivided {
            self.said.push(Said {
                length: between.len(),
                speaker: None,
            });
            self.said.extend(next.said);
        }
        if let (Some(origins), Some(more)) = (&mut self.origins, next.origins) {
            origins.extend(between.len(), more);
        }
        add_language(&mut self.heard, between.len(), &Arc::default());
        for run in &next.heard {
            add_language(&mut self.heard, run.text.len(), &run.language);
        }
        self.text.push_str(between);
        self.text.push_str(&next.text);
        if self.language != next.language {
            self.language = None;
        }
        if self.mark != Mark::Undivided {
            if self.mark.speaker().is_none() {
                self.voice = next.voice;
            }
            self.mark = Mark::of(&self.text, &self.said);
        }
        self.speaker = speaker.or(next.speaker);
        self.cut = next.cut;
        self.absorbs.push(next.id);
        self.shared.extend(next.shared);
    }

    fn heard_in(&self, text: &str, start: usize, end: usize) -> Arc<[LanguageRun]> {
        if *self.text != *text {
            return Arc::default();
        }
        let runs = cut_languages(&self.heard, start, end);
        told_languages(runs, &self.recognizer.source)
    }

    pub fn turn(
        &self,
        shared: &Shared,
        text: &str,
        phase: TurnPhase,
        state: TargetState,
    ) -> Arc<Turn> {
        let said = trimmed(text);
        let start = said.as_ptr() as usize - text.as_ptr() as usize;
        Arc::new(Turn {
            id: self.id,
            place: self.place,
            after: self.after,
            channel: Channel::Peer,
            origin: Origin::Spoken,
            source: Text {
                text: said.into(),
                language: told_in(shared, self.language.as_ref()),
            },
            heard: self.heard_in(text, start, start + said.len()),
            targets: vec![Target {
                language: target(shared),
                state,
            }],
            phase,
            started: self.started,
        })
    }
}

fn letters(text: &str) -> usize {
    text.chars().count()
}

fn is_revisable(provider: &str) -> bool {
    provider == "elevenlabs_scribe"
}

fn is_cloud(provider: &str) -> bool {
    matches!(
        provider,
        "soniox"
            | "deepgram"
            | "gemini_transcribe"
            | "qwen_audio"
            | "elevenlabs_scribe"
            | "rolling_free"
    )
}

fn separator(before: &str, after: &str) -> &'static str {
    if before.ends_with(is_space) || after.starts_with(is_space) {
        ""
    } else {
        " "
    }
}

fn target(shared: &Shared) -> Arc<str> {
    let targets = &shared.settings.peer.targets;
    targets.first().cloned().unwrap_or_default()
}

pub fn spoken_in(shared: &Shared, heard: Option<&str>) -> Option<Arc<str>> {
    let peer = &shared.settings.peer;
    match heard.map(trimmed).filter(|heard| !heard.is_empty()) {
        Some(heard) => {
            let heard = heard.replace('_', "-").to_lowercase();
            if heard == "zh" {
                Some("zh".into())
            } else {
                language_info(&heard).map(|language| language.code.into())
            }
        }
        None if peer.detected => Some(AUTO.into()),
        None => Some(peer.source.clone()),
    }
}

fn told_in(shared: &Shared, heard: Option<&Arc<str>>) -> Arc<str> {
    let known = spoken_in(shared, heard.map(|heard| &**heard));
    known.or(heard.cloned()).unwrap_or_else(|| AUTO.into())
}

fn context_for(
    now: Time,
    shared: &Shared,
    without: TurnId,
    language: &str,
    most: usize,
) -> Vec<Memory> {
    let settings = &shared.settings;
    shared.context.recent(
        now,
        &Wanted {
            channel: Channel::Peer,
            own: Some(&settings.own.source),
            peer: (!settings.peer.detected).then_some(language),
            without: Some(without),
            most,
        },
    )
}

fn freeze(
    now: Time,
    shared: &Shared,
    context: &mut Option<Vec<Memory>>,
    id: TurnId,
    language: Option<Arc<str>>,
    kind: Kind,
) {
    match context {
        Some(_) if kind == Kind::Continuation => {}
        Some(memories) => {
            let old = memories
                .iter_mut()
                .filter(|known| now.since(known.entry.at) >= WINDOW_MS);
            old.for_each(|memory| memory.entry.translations.clear());
        }
        None => {
            let language = language.unwrap_or_else(|| shared.settings.peer.source.clone());
            *context = Some(context_for(now, shared, id, &language, ENTRIES));
        }
    }
}
