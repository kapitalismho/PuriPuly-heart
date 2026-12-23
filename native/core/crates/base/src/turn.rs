use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub use puripuly_messages::Channel;

use crate::Time;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TurnId(pub u64);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Text {
    pub text: Arc<str>,
    pub language: Arc<str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TurnPhase {
    Open,
    Closed,
    Complete,
    Failed,
    Cancelled,
    Expired,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetState {
    Pending,
    Ready(Arc<str>),
    Failed,
    Cancelled,
    Expired,
    SourceOnly,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Target {
    pub language: Arc<str>,
    pub state: TargetState,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Turn {
    pub id: TurnId,
    pub channel: Channel,
    pub typed: bool,
    pub source: Text,
    pub targets: Vec<Target>,
    pub phase: TurnPhase,
    pub started: Time,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextEntry {
    pub channel: Channel,
    pub origin: Arc<str>,
    pub source: Text,
    pub translations: Vec<Text>,
    pub at: Time,
}

impl Turn {
    pub fn settled(&self) -> bool {
        !matches!(self.phase, TurnPhase::Open | TurnPhase::Closed)
    }
}
