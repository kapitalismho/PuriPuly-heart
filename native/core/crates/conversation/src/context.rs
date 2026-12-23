use std::sync::Arc;

use puripuly_base::{Channel, ContextEntry, Text, Time, TurnId};

use crate::text::trimmed;

pub const WINDOW_MS: u64 = 60_000;
pub const ENTRIES: usize = 4;
const SHORTEST: usize = 2;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Memory {
    pub turn: TurnId,
    pub version: u32,
    pub entry: ContextEntry,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Context {
    own: Vec<Memory>,
    peer: Vec<Memory>,
}

pub struct Wanted<'a> {
    pub channel: Channel,
    pub own: Option<&'a str>,
    pub peer: Option<&'a str>,
    pub without: Option<TurnId>,
    pub most: usize,
}

impl Context {
    pub fn recent(&self, now: Time, wanted: &Wanted) -> Vec<Memory> {
        let (first, second) = match wanted.channel {
            Channel::Own => (&self.own, &self.peer),
            Channel::Peer => (&self.peer, &self.own),
        };
        let mut found: Vec<&Memory> = first
            .iter()
            .chain(second)
            .filter(|memory| {
                let language = match memory.entry.channel {
                    Channel::Own => wanted.own,
                    Channel::Peer => wanted.peer,
                };
                now.since(memory.entry.at) < WINDOW_MS
                    && Some(memory.turn) != wanted.without
                    && language.is_none_or(|language| *memory.entry.source.language == *language)
            })
            .collect();
        found.sort_by_key(|memory| memory.entry.at);
        let skipped = found.len().saturating_sub(wanted.most);
        found.into_iter().skip(skipped).cloned().collect()
    }

    pub fn remember(&mut self, now: Time, turn: TurnId, origin: &'static str, source: &Text) {
        let text = trimmed(&source.text);
        if text.chars().nth(SHORTEST - 1).is_none() {
            return;
        }
        let channel = if origin == "peer" {
            Channel::Peer
        } else {
            Channel::Own
        };
        let text = if text.len() == source.text.len() {
            source.text.clone()
        } else {
            text.into()
        };
        self.put(Memory {
            turn,
            version: 0,
            entry: ContextEntry {
                channel,
                origin: origin.into(),
                source: Text {
                    text,
                    language: source.language.clone(),
                },
                translations: Vec::new(),
                at: now,
            },
        });
    }

    pub fn put(&mut self, memory: Memory) {
        let entries = match memory.entry.channel {
            Channel::Own => &mut self.own,
            Channel::Peer => &mut self.peer,
        };
        entries.retain(|known| known.turn != memory.turn);
        if entries.len() == ENTRIES {
            entries.remove(0);
        }
        entries.push(memory);
    }

    pub fn translated(&mut self, turn: TurnId, version: u32, translation: Text) {
        if trimmed(&translation.text).is_empty() {
            return;
        }
        let known = self
            .own
            .iter_mut()
            .chain(&mut self.peer)
            .find(|memory| memory.turn == turn && memory.version == version);
        if let Some(memory) = known {
            let translations = &mut memory.entry.translations;
            translations.retain(|known| known.language != translation.language);
            translations.push(translation);
        }
    }

    pub fn replace(&mut self, old: &[TurnId], new: Vec<Memory>) {
        let Some(first) = self
            .peer
            .iter()
            .position(|memory| old.contains(&memory.turn))
        else {
            return;
        };
        let mut rest = self.peer.split_off(first);
        rest.retain(|memory| !old.contains(&memory.turn));
        self.peer.extend(new);
        self.peer.append(&mut rest);
        let surplus = self.peer.len().saturating_sub(ENTRIES);
        self.peer.drain(..surplus);
    }

    pub fn of(&self, turn: TurnId) -> Option<&Memory> {
        self.peer.iter().find(|memory| memory.turn == turn)
    }

    pub fn clear(&mut self) {
        self.own.clear();
        self.peer.clear();
    }

    pub fn clear_peer(&mut self) {
        self.peer.clear();
    }
}

pub fn entries(memories: &[Memory]) -> Arc<[ContextEntry]> {
    memories.iter().map(|memory| memory.entry.clone()).collect()
}
