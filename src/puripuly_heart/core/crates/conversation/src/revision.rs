use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use puripuly_base::speech::{LanguageRun, SpeakerRun, SpeechId};
use puripuly_base::{Channel, Piece, TargetState, Time, TurnId, TurnPhase};

use crate::context::{ENTRIES, Memory};
use crate::machine::{Effect, Kind, Shared};
use crate::peer::{CAPTION_MS, Passage, Peer, spoken_in};
use crate::speakers::{Group, Mark, Said, cut_said, groups};
use crate::text::{covers, cut_languages, trimmed};

const KEPT: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Origin {
    speech: Option<SpeechId>,
    start: usize,
    end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Origins(Vec<Origin>);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Commit {
    speech: SpeechId,
    length: usize,
    said: Vec<Said>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Family {
    number: u64,
    translated: bool,
    members: Vec<TurnId>,
    lines: Vec<(TurnId, Range<usize>)>,
    outdated: Vec<TurnId>,
    leaving: Vec<(TurnId, bool)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Revisable {
    commits: VecDeque<Commit>,
    families: VecDeque<Family>,
    count: u64,
}

struct Part {
    passage: Passage,
    group: Group,
    overlaps: Vec<usize>,
    changed: bool,
}

impl Family {
    fn tell(&mut self, passage: &Passage) {
        let new = &passage.told_at;
        self.outdated.retain(|line| !passage.is_told_as(*line));
        self.lines.retain(|(line, old)| {
            let apart = old.end <= new.start || new.end <= old.start;
            if !apart && !passage.is_told_as(*line) {
                self.outdated.push(*line);
            }
            apart && !passage.is_told_as(*line)
        });
        self.lines.push((passage.id, passage.told_at.clone()));
        self.lines.sort_by_key(|(_, line)| line.start);
    }

    fn untold(&self, passage: &Passage) -> Vec<Range<usize>> {
        let end = passage.at + passage.text.len();
        let mut from = passage.at;
        let mut untold = Vec::new();
        for (_, line) in self.lines.iter().filter(|(_, line)| line.start < end) {
            if from < line.start {
                untold.push(from..line.start);
            }
            from = from.max(line.end);
        }
        if from < end {
            untold.push(from..end);
        }
        let words = |range: &Range<usize>| {
            let range = range.start - passage.at..range.end - passage.at;
            !trimmed(&passage.text[range]).is_empty()
        };
        untold.retain(words);
        untold
    }

    fn fits(&self, passage: &Passage) -> bool {
        let new = &passage.told_at;
        self.lines.iter().all(|(line, old)| {
            if passage.is_told_as(*line) {
                new.start <= old.start && old.end <= new.end
            } else {
                old.end <= new.start || new.end <= old.start
            }
        })
    }
}

impl Origins {
    pub fn new(speech: SpeechId, start: usize, end: usize) -> Self {
        Self(vec![Origin {
            speech: Some(speech),
            start,
            end,
        }])
    }

    pub fn extend(&mut self, between: usize, more: Self) {
        if between > 0 {
            self.0.push(Origin {
                speech: None,
                start: 0,
                end: between,
            });
        }
        self.0.extend(more.0);
    }

    fn cut(parts: &[&Origin], start: usize, end: usize) -> Self {
        let mut offset = 0;
        let cut = parts.iter().filter_map(|part| {
            let (from, to) = (offset, offset + part.end - part.start);
            offset = to;
            (from < end && to > start).then(|| Origin {
                speech: part.speech,
                start: part.start + start.saturating_sub(from),
                end: part.start + to.min(end) - from,
            })
        });
        Self(cut.collect())
    }
}

impl Revisable {
    pub fn commit(&mut self, speech: SpeechId, length: usize, said: &[Said]) {
        self.commits.push_back(Commit {
            speech,
            length,
            said: said.to_vec(),
        });
        if self.commits.len() > KEPT {
            self.commits.pop_front();
        }
    }

    pub fn of(&self, id: TurnId) -> Option<u64> {
        self.families
            .iter()
            .find(|family| family.members.contains(&id))
            .map(|family| family.number)
    }

    pub fn members(&self, id: TurnId) -> &[TurnId] {
        let mut families = self.families.iter();
        let family = families.find(|family| family.members.contains(&id));
        family.map_or(&[], |family| &family.members)
    }

    pub fn end(&self, family: Option<u64>, passages: &[Passage]) -> usize {
        let family = self
            .families
            .iter()
            .find(|known| Some(known.number) == family);
        let members = family.map_or(&[][..], |family| &family.members);
        let members = passages
            .iter()
            .filter(|passage| members.contains(&passage.id));
        let ends = members.map(|passage| passage.at + passage.text.len());
        ends.max().unwrap_or_default()
    }

    pub fn told(&mut self, passage: &Passage) {
        let mut families = self.families.iter_mut();
        if let Some(family) = families.find(|family| family.members.contains(&passage.id)) {
            family.tell(passage);
        }
    }

    pub fn break_off(
        &mut self,
        shared: &mut Shared,
        repaired: &[TurnId],
        mut passages: Vec<Passage>,
    ) -> Vec<Passage> {
        let unfinished = |family: &&mut Family| {
            let mut members = family.members.iter();
            members.any(|member| repaired.contains(member))
        };
        let mut families: Vec<&mut Family> = self.families.iter_mut().filter(unfinished).collect();
        for passage in passages.iter_mut().filter(|known| known.outcome.is_some()) {
            if let Some(family) = family_of(&mut families, passage.id) {
                if family.fits(passage) {
                    family.tell(passage);
                } else {
                    passage.outcome = None;
                }
            }
        }
        let mut left = Vec::with_capacity(passages.len());
        for passage in passages {
            let Some(family) = family_of(&mut families, passage.id) else {
                left.push(passage);
                continue;
            };
            let from = left.len();
            for words in family.untold(&passage) {
                let id = if family.lines.iter().any(|(line, _)| *line == passage.id) {
                    shared.next_turn()
                } else {
                    passage.id
                };
                let part = passage.cancelled(shared, id, words);
                family.members.push(id);
                family.tell(&part);
                left.push(part);
            }
            if passage.outcome.is_some() {
                left.push(passage);
            }
            left[from..].sort_by_key(|part| part.told_at.start);
        }
        for line in families.iter().flat_map(|family| &family.outdated) {
            shared.tell(Effect::Withdrawn(*line));
        }
        for passage in &mut left {
            if let Some(family) = family_of(&mut families, passage.id)
                && let Some(turn) = &mut passage.outcome
            {
                let mut lines = family.lines.iter().rev();
                let before = lines.find(|(_, line)| line.start < passage.told_at.start);
                Arc::make_mut(turn).after = before.map(|(before, _)| *before);
            }
        }
        left
    }

    pub fn is_translated(&self, id: TurnId) -> bool {
        let mut families = self.families.iter();
        families.any(|family| family.translated && family.members.contains(&id))
    }

    pub fn join(&mut self, family: Option<u64>, id: TurnId, translated: bool) -> u64 {
        let known = self
            .families
            .iter()
            .position(|known| Some(known.number) == family);
        let mut family = match known.and_then(|index| self.families.remove(index)) {
            Some(family) => family,
            None => {
                self.count += 1;
                Family {
                    number: self.count,
                    translated,
                    members: Vec::new(),
                    lines: Vec::new(),
                    outdated: Vec::new(),
                    leaving: Vec::new(),
                }
            }
        };
        if !family.members.contains(&id) {
            family.members.push(id);
        }
        let number = family.number;
        self.families.push_back(family);
        if self.families.len() > KEPT {
            self.families.pop_front();
        }
        number
    }

    pub fn over(&mut self, id: TurnId) -> bool {
        let leaving = self
            .families
            .iter_mut()
            .flat_map(|family| &mut family.leaving);
        let mut known = false;
        for (_, over) in leaving.filter(|(left, _)| *left == id) {
            *over = true;
            known = true;
        }
        known
    }

    pub fn lives(&self, id: TurnId, passages: &[Passage]) -> bool {
        let family = self
            .families
            .iter()
            .find(|family| family.members.contains(&id));
        family.is_none_or(|family| family.lives(passages))
    }
}

impl Family {
    fn lives(&self, passages: &[Passage]) -> bool {
        let members = passages
            .iter()
            .filter(|passage| self.members.contains(&passage.id) && passage.shown.is_some())
            .map(|passage| passage.over);
        let mut over = members
            .chain(self.leaving.iter().map(|(_, over)| *over))
            .peekable();
        over.peek().is_none() || over.any(|over| !over)
    }
}

impl Peer {
    pub fn speakers_revised(
        &mut self,
        now: Time,
        shared: &mut Shared,
        speech: SpeechId,
        speakers: &[SpeakerRun],
    ) {
        let commits = &mut self.revisable.commits;
        let Some(commit) = commits.iter_mut().find(|commit| commit.speech == speech) else {
            return;
        };
        let ranges = speakers.iter().map(|run| (run.text.start, run.text.end));
        if !covers(ranges, commit.length) {
            return;
        }
        let said: Vec<Said> = speakers
            .iter()
            .map(|run| Said {
                length: run.text.len(),
                speaker: run.speaker.clone(),
            })
            .collect();
        if commit.said == said {
            return;
        }
        commit.said = said;
        for index in 0..self.revisable.families.len() {
            let family = &self.revisable.families[index];
            let touched = self.passages.iter().any(|passage| {
                let mut origins = passage.origins.iter().flat_map(|origins| &origins.0);
                family.members.contains(&passage.id)
                    && origins.any(|origin| origin.speech == Some(speech))
            });
            if touched && family.lives(&self.passages) {
                self.revise(now, shared, index);
            }
        }
    }

    fn revise(&mut self, now: Time, shared: &mut Shared, family: usize) {
        let members = std::mem::take(&mut self.revisable.families[family].members);
        let first = self
            .passages
            .iter()
            .position(|passage| members.contains(&passage.id));
        let Some(first) = first else {
            return;
        };
        let (old, rest): (Vec<Passage>, Vec<Passage>) = self
            .passages
            .drain(..)
            .partition(|passage| members.contains(&passage.id));
        self.passages = rest;

        let origins: Vec<&Origin> = old
            .iter()
            .flat_map(|passage| &passage.origins)
            .flat_map(|origins| &origins.0)
            .collect();
        let text: String = old.iter().map(|passage| passage.text.as_str()).collect();
        let said: Vec<Said> = origins
            .iter()
            .flat_map(|origin| self.said(origin))
            .collect();
        let mut end = 0;
        let ranges: Vec<(usize, usize)> = old
            .iter()
            .map(|passage| {
                let start = end;
                end += passage.text.len();
                (start, end)
            })
            .collect();
        let mut heard: Vec<LanguageRun> = Vec::new();
        for (passage, (start, _)) in old.iter().zip(&ranges) {
            heard.extend(passage.heard.iter().map(|run| LanguageRun {
                text: run.text.start + start..run.text.end + start,
                language: run.language.clone(),
            }));
        }

        let parts = arrange(&old, &ranges, &regroup(&old, &ranges, &text, &said), shared);
        let kept: Vec<TurnId> = parts.iter().map(|part| part.passage.id).collect();
        let left: Vec<(TurnId, bool)> = old
            .iter()
            .filter(|passage| passage.shown.is_some() && !kept.contains(&passage.id))
            .map(|passage| (passage.id, passage.over))
            .collect();
        let mut memories: Vec<Memory> = Vec::new();
        let mut changed: Vec<TurnId> = Vec::new();
        let mut revised = Vec::new();
        for part in parts {
            let Part {
                mut passage,
                group,
                overlaps,
                changed: content,
            } = part;
            let said = cut_said(&said, group.start, group.end);
            passage.at = group.start;
            let known = shared.context.of(passage.id).cloned();
            let mut memory = None;
            let before = revised.last().map(|last: &Passage| last.id);
            if passage.after.is_some() {
                passage.after = before;
                if let Some(turn) = &mut passage.outcome {
                    Arc::make_mut(turn).after = before;
                }
            }
            if content || passage.said != said {
                let words = &text[group.start..group.end];
                passage.mark = Mark::of(words, &said);
                let voice = self.colors.voice(&passage.mark, true);
                let recolored = voice != passage.voice;
                passage.voice = voice;
                passage.speaker = passage.mark.speaker().cloned();
                passage.said = said;
                if content {
                    passage.context = Some(rebuilt(&passage, &old, &overlaps, &memories, &changed));
                    passage.rewrite(now, &old, &overlaps, &kept, words, &group);
                    passage.heard = cut_languages(&heard, group.start, group.end);
                    passage.origins = Some(Origins::cut(&origins, group.start, group.end));
                    passage.after = before;
                    passage.freeze_context(now, shared, Kind::Repair);
                    changed.push(passage.id);
                    memory = Some(remembered(&passage, shared));
                } else if recolored
                    && let Some(shown) = passage.shown.as_ref().filter(|_| !passage.over)
                {
                    let piece = Arc::new(Piece {
                        voice: passage.voice.clone(),
                        ..Piece::clone(shown)
                    });
                    passage.shown = Some(piece.clone());
                    if passage.drawn {
                        shared.tell(Effect::Piece(piece));
                    }
                }
            }
            memories.push(
                memory
                    .or(known)
                    .unwrap_or_else(|| remembered(&passage, shared)),
            );
            for index in overlaps {
                let old = old[index].id;
                for later in &mut self.passages {
                    if let Some((before, _)) = &mut later.continues
                        && *before == old
                        && content
                    {
                        *before = passage.id;
                    }
                }
            }
            revised.push(passage);
        }

        if self.last.is_some_and(|last| members.contains(&last)) {
            self.last = kept.last().copied();
        }
        self.passages.splice(first..first, revised);
        let known = &mut self.revisable.families[family];
        known.members.clone_from(&kept);
        known.leaving.extend(left);
        if !changed.is_empty() {
            shared.context.replace(&members, memories);
        }
        self.drop_jobs(shared, |job| {
            members.contains(&job.turn()) && !kept.contains(&job.turn())
        });
        let mut forgotten = members;
        forgotten.retain(|id| changed.contains(id) || !kept.contains(id));
        self.forget_translations(|turn| forgotten.contains(&turn));
        for id in changed {
            self.ask(now, shared, id, Kind::Repair, true);
        }
        self.publish(shared);
    }

    fn said(&self, origin: &Origin) -> Vec<Said> {
        let commits = &self.revisable.commits;
        let commit = commits
            .iter()
            .find(|commit| Some(commit.speech) == origin.speech);
        let said = commit
            .map(|commit| cut_said(&commit.said, origin.start, origin.end))
            .unwrap_or_default();
        if said.iter().map(|part| part.length).sum::<usize>() == origin.end - origin.start {
            return said;
        }
        vec![Said {
            length: origin.end - origin.start,
            speaker: None,
        }]
    }
}

impl Passage {
    fn is_told_as(&self, line: TurnId) -> bool {
        line == self.id || self.replaces.contains(&line)
    }

    fn lives(&self) -> bool {
        if self.shown.is_some() {
            !self.over
        } else {
            !self.orphaned
        }
    }

    fn never_seen(&self) -> bool {
        if self.accepted < self.version {
            self.unseen
        } else {
            !self.drawn
        }
    }

    fn cancelled(&self, shared: &Shared, id: TurnId, words: Range<usize>) -> Self {
        let (start, end) = (words.start - self.at, words.end - self.at);
        let mut part = Self {
            id,
            text: self.text[start..end].to_owned(),
            heard: cut_languages(&self.heard, start, end),
            at: words.start,
            told_at: words,
            replaces: Vec::new(),
            ..self.clone()
        };
        let state = TargetState::Cancelled;
        part.outcome = Some(part.turn(shared, &part.text, TurnPhase::Cancelled, state));
        part
    }

    fn rewrite(
        &mut self,
        now: Time,
        old: &[Self],
        overlaps: &[usize],
        kept: &[TurnId],
        words: &str,
        group: &Group,
    ) {
        self.continues.clone_from(&old[overlaps[0]].continues);
        self.version += 1;
        self.orphaned = false;
        let mut before = overlaps.iter().map(|index| &old[*index]);
        self.unseen = before.all(|line| line.never_seen() && line.closed.after(CAPTION_MS) <= now);
        self.text = words.to_owned();
        self.language.clone_from(&group.language);
        self.needs.clear();
        for before in overlaps.iter().map(|index| &old[*index]) {
            let more = before.needs.iter().filter(|_| before.shown.is_none());
            for id in std::iter::once(&before.id).chain(more) {
                add(&mut self.needs, *id, self.id);
            }
            if kept.contains(&before.id) {
                continue;
            }
            for id in std::iter::once(&before.id).chain(&before.replaces) {
                add(&mut self.replaces, *id, self.id);
                add(&mut self.absorbs, *id, self.id);
            }
            for id in &before.absorbs {
                add(&mut self.absorbs, *id, self.id);
            }
        }
    }
}

fn family_of<'a>(families: &'a mut [&mut Family], id: TurnId) -> Option<&'a mut Family> {
    let mut families = families.iter_mut();
    families
        .find(|family| family.members.contains(&id))
        .map(|family| &mut **family)
}

fn add(ids: &mut Vec<TurnId>, id: TurnId, own: TurnId) {
    if id != own && !ids.contains(&id) {
        ids.push(id);
    }
}

fn remembered(passage: &Passage, shared: &Shared) -> Memory {
    let language = spoken_in(shared, passage.language.as_deref()).or(passage.language.clone());
    passage.memory(language.unwrap_or_default())
}

fn regroup(old: &[Passage], ranges: &[(usize, usize)], text: &str, said: &[Said]) -> Vec<Group> {
    let whole = |index: usize, end: usize| Group {
        start: ranges[index].0,
        end,
        language: old[index].language.clone(),
    };
    let mut found = Vec::new();
    let mut index = 0;
    while index < old.len() {
        let mut stop = index + 1;
        if !old[index].lives() {
            found.push(whole(index, ranges[index].1));
            index = stop;
            continue;
        }
        while stop < old.len() && old[stop].lives() {
            stop += 1;
        }
        let (start, end) = (ranges[index].0, ranges[stop - 1].1);
        let languages: Vec<LanguageRun> = (index..stop)
            .map(|index| LanguageRun {
                text: ranges[index].0 - start..ranges[index].1 - start,
                language: old[index].language.clone().unwrap_or_default(),
            })
            .collect();
        let parts = groups(
            &text[start..end],
            &languages,
            &cut_said(said, start, end),
            true,
        );
        if parts.is_empty() {
            found.push(whole(index, end));
        }
        found.extend(parts.into_iter().map(|part| Group {
            start: part.start + start,
            end: part.end + start,
            ..part
        }));
        index = stop;
    }
    found
}

fn arrange(
    old: &[Passage],
    ranges: &[(usize, usize)],
    found: &[Group],
    shared: &mut Shared,
) -> Vec<Part> {
    let exact = |group: &Group| {
        (0..old.len()).find(|index| {
            ranges[*index] == (group.start, group.end) && old[*index].language == group.language
        })
    };
    let mut used: Vec<usize> = found.iter().filter_map(exact).collect();
    let mut parts = Vec::with_capacity(found.len());
    for group in found {
        let overlaps: Vec<usize> = (0..old.len())
            .filter(|index| ranges[*index].0 < group.end && ranges[*index].1 > group.start)
            .collect();
        let same = exact(group);
        let reused = same.or_else(|| overlaps.iter().copied().find(|index| !used.contains(index)));
        let passage = match reused {
            Some(index) => {
                used.push(index);
                old[index].clone()
            }
            None => {
                let parent = &old[overlaps[0]];
                Passage {
                    id: shared.next_turn(),
                    version: 0,
                    accepted: 0,
                    context: None,
                    absorbs: Vec::new(),
                    replaces: Vec::new(),
                    told_at: 0..0,
                    needs: Vec::new(),
                    shown: None,
                    drawn: false,
                    whole: false,
                    over: false,
                    orphaned: false,
                    settled: false,
                    told: false,
                    outcome: None,
                    ..parent.clone()
                }
            }
        };
        parts.push(Part {
            passage,
            group: group.clone(),
            overlaps,
            changed: same.is_none(),
        });
    }
    parts
}

fn rebuilt(
    passage: &Passage,
    old: &[Passage],
    overlaps: &[usize],
    memories: &[Memory],
    changed: &[TurnId],
) -> Vec<Memory> {
    let known = old.iter().find(|known| known.id == passage.id);
    let original = known.unwrap_or(&old[overlaps[0]]);
    let original = original.context.as_deref().unwrap_or_default();
    let family = |memory: &&Memory| {
        memory.entry.channel == Channel::Peer && old.iter().any(|known| known.id == memory.turn)
    };
    let mut context: Vec<Memory> = original
        .iter()
        .filter(|memory| !family(memory))
        .cloned()
        .collect();
    for memory in memories {
        let frozen = original
            .iter()
            .find(|frozen| frozen.turn == memory.turn && frozen.version == memory.version);
        if let Some(frozen) = frozen {
            context.push(frozen.clone());
        } else if changed.contains(&memory.turn) {
            context.push(memory.clone());
        }
    }
    context.sort_by_key(|memory| memory.entry.at);
    let surplus = context.len().saturating_sub(ENTRIES);
    context.drain(..surplus);
    context
}
