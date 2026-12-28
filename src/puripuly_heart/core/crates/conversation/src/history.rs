use std::collections::VecDeque;
use std::sync::Arc;

use puripuly_base::speech::LanguageRun;
use puripuly_base::{Channel, Origin, TargetState, Text, Turn, TurnId, TurnPhase};

const MOST: usize = 1_000;
const SPARE: usize = 500;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub id: TurnId,
    pub channel: Channel,
    pub origin: Origin,
    pub time: Arc<str>,
    pub active: bool,
    pub source: Text,
    pub heard: Arc<[LanguageRun]>,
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

    pub fn apply(&mut self, turn: &Turn, now: impl FnOnce() -> String) -> bool {
        let waits = match turn.origin {
            Origin::Direct => turn.phase != TurnPhase::Complete,
            Origin::Spoken if turn.channel == Channel::Own => false,
            _ => turn
                .targets
                .iter()
                .all(|target| target.state == TargetState::Pending),
        };
        if waits {
            return false;
        }
        let known = self.entries.iter().rposition(|entry| entry.id == turn.id);
        let time = known.map_or_else(|| now().into(), |index| self.entries[index].time.clone());
        let entry = entry(time, turn);
        match known {
            Some(index) if self.entries[index] == entry => return false,
            Some(index) => self.entries[index] = entry,
            None => {
                let index = turn
                    .after
                    .and_then(|before| self.entries.iter().rposition(|entry| entry.id == before))
                    .map_or(self.entries.len(), |index| index + 1);
                self.entries.insert(index, entry);
                if self.entries.len() > MOST + SPARE {
                    self.entries.drain(..SPARE);
                }
            }
        }
        true
    }

    pub fn withdraw(&mut self, turn: TurnId) -> Option<Channel> {
        let index = self.entries.iter().rposition(|entry| entry.id == turn)?;
        self.entries.remove(index).map(|entry| entry.channel)
    }
}

fn entry(time: Arc<str>, turn: &Turn) -> Entry {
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
        origin: turn.origin,
        time,
        active: !turn.typed() && !turn.settled(),
        source: turn.source.clone(),
        heard: turn.heard.clone(),
        failed: failed && translations.is_empty(),
        translations,
        readable: matches!(
            turn.phase,
            TurnPhase::Closed | TurnPhase::Complete | TurnPhase::Failed
        ),
    }
}
