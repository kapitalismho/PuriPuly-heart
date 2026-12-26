use puripuly_base::Time;
use serde::{Deserialize, Serialize};

pub const PATIENCE_MS: u64 = 2_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Starting,
    Serving,
    Closing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Found {
    Created,
    Taken,
    Gone,
    Owner(Phase),
    Silent,
    Foreign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Next {
    Create,
    Ask,
    Own,
    Relay,
    Refuse(Refusal),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Refusal {
    Busy,
    AlreadyRunning,
    Foreign,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Launching {
    attended: bool,
    until: Time,
}

impl Launching {
    pub fn new(attended: bool, now: Time) -> Self {
        Self {
            attended,
            until: now.after(PATIENCE_MS),
        }
    }

    pub fn on_event(&self, now: Time, found: Found) -> Next {
        match found {
            Found::Created => Next::Own,
            Found::Taken if now < self.until => Next::Ask,
            Found::Gone => Next::Create,
            Found::Owner(Phase::Serving) if self.attended => Next::Relay,
            Found::Foreign => Next::Refuse(Refusal::Foreign),
            Found::Taken | Found::Owner(_) | Found::Silent => Next::Refuse(if self.attended {
                Refusal::Busy
            } else {
                Refusal::AlreadyRunning
            }),
        }
    }
}
