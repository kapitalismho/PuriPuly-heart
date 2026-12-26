use puripuly_messages::{VoiceOutcome, VoicePhase};
use puripuly_settings::Hand;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::plan::{Reason, Said, Turn};

#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    pub enabled: bool,
    pub hand: Hand,
    pub generation: u64,
    pub session: Option<Uuid>,
    pub seq: u64,
    pub ms: u64,
    pub epoch: u64,
    pub turn: u64,
    pub state: &'static str,
    pub reason: Option<Reason>,
    pub running: bool,
    pub available: bool,
    pub capture_available: bool,
    pub ready: bool,
    pub last_command: Option<LastCommand>,
    pub last_decision: Option<LastDecision>,
    pub last_terminal: Option<LastGesture>,
    pub last_loss: Option<LastGesture>,
    pub phase: VoicePhase,
    pub result: Option<Shown>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Shown {
    pub outcome: VoiceOutcome,
    pub heard: Option<Said>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LastCommand {
    pub kind: &'static str,
    pub reason: Option<Reason>,
    pub turn: Turn,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LastDecision {
    pub turn: Turn,
    pub status: &'static str,
    pub route: Option<&'static str>,
    pub reason: Option<Reason>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Happened {
    Command(LastCommand),
    Decision(LastDecision),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LastGesture {
    pub kind: &'static str,
    pub turn: Turn,
    pub seq: u64,
    pub ms: u64,
    pub reason: Option<Reason>,
    pub can_seal: bool,
}

impl Status {
    pub fn to_json(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "hand": self.hand,
            "generation": self.generation,
            "session": self.session,
            "seq": self.seq,
            "ms": self.ms,
            "epoch": self.epoch,
            "turn": self.turn,
            "state": self.state,
            "reason": self.reason,
            "worker_running": self.running,
            "available": self.available,
            "capture_available": self.capture_available,
            "ready": self.ready,
            "last_command": self.last_command.as_ref().map(LastCommand::to_json),
            "last_decision": self.last_decision.as_ref().map(LastDecision::to_json),
            "last_terminal": self.last_terminal.as_ref().map(LastGesture::to_json),
            "last_loss": self.last_loss.as_ref().map(LastGesture::to_json),
        })
    }
}

impl Happened {
    pub fn to_json(&self) -> Value {
        match self {
            Self::Command(last) => last.to_json(),
            Self::Decision(last) => last.to_json(),
        }
    }
}

impl LastCommand {
    fn to_json(&self) -> Value {
        json!({
            "kind": self.kind,
            "reason": self.reason,
            "session": self.turn.session,
            "epoch": self.turn.epoch,
            "turn": self.turn.number,
        })
    }
}

impl LastDecision {
    fn to_json(&self) -> Value {
        json!({
            "kind": "decision",
            "session": self.turn.session,
            "epoch": self.turn.epoch,
            "turn": self.turn.number,
            "status": self.status,
            "route": self.route,
            "reason": self.reason,
        })
    }
}

impl LastGesture {
    fn to_json(&self) -> Value {
        json!({
            "kind": self.kind,
            "session": self.turn.session,
            "epoch": self.turn.epoch,
            "turn": self.turn.number,
            "seq": self.seq,
            "ms": self.ms,
            "reason": self.reason,
            "can_seal": self.can_seal,
        })
    }
}
