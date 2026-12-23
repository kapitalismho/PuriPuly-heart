use std::collections::VecDeque;

use puripuly_base::{Channel, TargetState, Text, Time, Turn, TurnId, TurnPhase};

const MOST: usize = 1_000;
const SPARE: usize = 500;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub id: TurnId,
    pub channel: Channel,
    pub typed: bool,
    pub at: Time,
    pub active: bool,
    pub source: Text,
    pub translations: Vec<Text>,
    pub failed: bool,
    pub readable: bool,
}

#[derive(Clone, Debug, Default)]
pub struct History {
    entries: VecDeque<Entry>,
}

impl History {
    pub fn entries(&self) -> &VecDeque<Entry> {
        &self.entries
    }

    pub fn apply(&mut self, now: Time, turn: &Turn) -> bool {
        if turn.typed
            && !turn
                .targets
                .iter()
                .any(|target| target.state != TargetState::Pending)
        {
            return false;
        }
        let known = self.entries.iter().rposition(|entry| entry.id == turn.id);
        let at = known.map_or(now, |index| self.entries[index].at);
        let entry = entry(at, turn);
        match known {
            Some(index) if self.entries[index] == entry => return false,
            Some(index) => self.entries[index] = entry,
            None => {
                self.entries.push_back(entry);
                if self.entries.len() > MOST + SPARE {
                    self.entries.drain(..SPARE);
                }
            }
        }
        true
    }

    pub fn withdraw(&mut self, turn: TurnId) -> bool {
        let known = self.entries.iter().rposition(|entry| entry.id == turn);
        known.is_some_and(|index| self.entries.remove(index).is_some())
    }
}

fn entry(at: Time, turn: &Turn) -> Entry {
    let translations: Vec<Text> = turn
        .targets
        .iter()
        .filter_map(|target| match &target.state {
            TargetState::Ready(text) if !text.trim().is_empty() => Some(Text {
                text: text.clone(),
                language: target.language.clone(),
            }),
            _ => None,
        })
        .collect();
    let failed = turn.phase == TurnPhase::Failed
        || turn
            .targets
            .iter()
            .any(|target| target.state == TargetState::Failed);
    Entry {
        id: turn.id,
        channel: turn.channel,
        typed: turn.typed,
        at,
        active: !turn.typed && !turn.settled(),
        source: turn.source.clone(),
        failed: failed && translations.is_empty(),
        translations,
        readable: matches!(
            turn.phase,
            TurnPhase::Closed | TurnPhase::Complete | TurnPhase::Failed
        ),
    }
}
