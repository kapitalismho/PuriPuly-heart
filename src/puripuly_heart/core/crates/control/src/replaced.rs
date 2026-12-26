use std::sync::Arc;

use puripuly_base::Channel;
use puripuly_listening::{Hearer, Service, State};
use puripuly_settings::Settings;
use serde_json::Value;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Replaced {
    own: Vec<Change>,
    peer: Vec<Change>,
}

#[derive(Clone, Debug, PartialEq)]
struct Change {
    before: Arc<Settings>,
    after: Arc<Settings>,
}

impl Change {
    fn chose(&self, channel: Channel) -> bool {
        choice(&self.before, channel) != choice(&self.after, channel)
    }
}

fn choice(settings: &Settings, channel: Channel) -> (&str, &str) {
    let intent = &settings.intent;
    let provider = match channel {
        Channel::Own => &intent.stt.provider,
        Channel::Peer => &intent.peer_stt.provider,
    };
    (provider.as_str(), &intent.stt.gpu_device_id)
}

impl Replaced {
    pub fn saved(&mut self, channel: Channel, before: &Arc<Settings>, after: &Arc<Settings>) {
        let changes = self.of(channel);
        let (Hearer::Recognizer(old), Hearer::Recognizer(new)) =
            (Hearer::new(before, channel), Hearer::new(after, channel))
        else {
            return;
        };
        let local = [&old, &new]
            .iter()
            .any(|hearer| matches!(hearer.service, Service::Local { .. }));
        if old != new && (local || !changes.is_empty()) {
            changes.push(Change {
                before: before.clone(),
                after: after.clone(),
            });
        }
    }

    pub fn moved(&mut self, channel: Channel, state: &State, settings: &Settings) -> bool {
        let changes = self.of(channel);
        if !state.wanted {
            changes.clear();
        }
        if changes.is_empty() {
            return false;
        }
        if let Some(plan) = &state.serving {
            let serves = |settings: &Settings| Hearer::new(settings, channel) == plan.hearer;
            if serves(settings) {
                changes.clear();
            } else if let Some(last) = changes.iter().rposition(|change| serves(&change.after)) {
                changes.drain(..=last);
            }
        }
        state.kept() && !changes.is_empty()
    }

    pub fn before(
        &self,
        channel: Channel,
        refused: &Hearer,
        settings: &Settings,
    ) -> Option<Settings> {
        if Hearer::new(settings, channel) != *refused {
            return None;
        }
        let changes = match channel {
            Channel::Own => &self.own,
            Channel::Peer => &self.peer,
        };
        let chose = changes.iter().any(|change| change.chose(channel));
        let mut current = settings.to_json();
        for change in changes.iter().rev() {
            if change.chose(channel) == chose {
                put_back(
                    &mut current,
                    &change.after.to_json(),
                    &change.before.to_json(),
                );
            }
        }
        let Value::Object(current) = current else {
            unreachable!("settings are an object")
        };
        Settings::from_json(&current)
            .ok()
            .filter(|before| before != settings)
    }

    pub fn put_back(&mut self, channel: Channel) {
        let changes = self.of(channel);
        let chose = changes.iter().any(|change| change.chose(channel));
        changes.retain(|change| change.chose(channel) != chose);
    }

    fn of(&mut self, channel: Channel) -> &mut Vec<Change> {
        match channel {
            Channel::Own => &mut self.own,
            Channel::Peer => &mut self.peer,
        }
    }
}

fn put_back(current: &mut Value, after: &Value, before: &Value) {
    use Value::Object;
    if let (Object(current), Object(after), Object(before)) = (&mut *current, after, before) {
        for (name, value) in current {
            if let (Some(after), Some(before)) = (after.get(name), before.get(name)) {
                put_back(value, after, before);
            }
        }
    } else if after != before && current == after {
        current.clone_from(before);
    }
}
