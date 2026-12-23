use std::sync::Arc;

use puripuly_base::{Channel, ContextEntry, Text, Time, TurnId};

const WINDOW_MS: u64 = 60_000;
const ENTRIES: usize = 4;
const SHORTEST: usize = 2;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Context {
    entries: Vec<(TurnId, ContextEntry)>,
}

impl Context {
    pub fn recent(&self, now: Time, language: &str) -> Arc<[ContextEntry]> {
        self.entries
            .iter()
            .map(|(_, entry)| entry)
            .filter(|entry| now.since(entry.at) < WINDOW_MS && *entry.source.language == *language)
            .cloned()
            .collect()
    }

    pub fn remember(&mut self, now: Time, turn: TurnId, typed: bool, source: &Text) {
        if source.text.chars().nth(SHORTEST - 1).is_none() {
            return;
        }
        if self.entries.len() == ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push((
            turn,
            ContextEntry {
                channel: Channel::Own,
                origin: if typed {
                    "manual".into()
                } else {
                    "self".into()
                },
                source: source.clone(),
                translations: Vec::new(),
                at: now,
            },
        ));
    }

    pub fn translated(&mut self, turn: TurnId, translation: Text) {
        if translation.text.trim().is_empty() {
            return;
        }
        if let Some((_, entry)) = self.entries.iter_mut().find(|(id, _)| *id == turn) {
            entry.translations.push(translation);
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}
