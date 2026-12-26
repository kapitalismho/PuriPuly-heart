use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub use puripuly_messages::Channel;

use crate::Time;
use crate::speech::{LanguageRun, Speaker};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Origin {
    Typed,
    Copied,
    Spoken,
    Direct,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Turn {
    pub id: TurnId,
    pub place: TurnId,
    pub after: Option<TurnId>,
    pub channel: Channel,
    pub origin: Origin,
    pub source: Text,
    pub heard: Arc<[LanguageRun]>,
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

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Voice {
    Undivided,
    Unclear,
    Known { speaker: Speaker, color: Option<u8> },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    pub id: TurnId,
    pub place: TurnId,
    pub source: Text,
    pub heard: Arc<[LanguageRun]>,
    pub target: Arc<str>,
    pub translation: Option<Arc<str>>,
    pub preview: bool,
    pub as_original: bool,
    pub absorbs: Vec<TurnId>,
    pub needs: Vec<TurnId>,
    pub voice: Voice,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Seen {
    Whole(Arc<str>),
    Partly,
    Over,
}

impl Origin {
    pub fn typed(self) -> bool {
        matches!(self, Self::Typed | Self::Copied)
    }
}

impl Turn {
    pub fn typed(&self) -> bool {
        self.origin.typed()
    }

    pub fn settled(&self) -> bool {
        !matches!(self.phase, TurnPhase::Open | TurnPhase::Closed)
    }
}
