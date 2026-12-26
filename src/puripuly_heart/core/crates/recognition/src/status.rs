use std::sync::Arc;

use puripuly_base::speech::Recognizer;
use puripuly_base::{Failure, Time};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Off,
    Idle,
    Connecting,
    Ready,
    Reconnecting,
    Resting {
        until: Time,
    },
    Failed,
    Stopping,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    pub recognizer: Option<Arc<Recognizer>>,
    pub phase: Phase,
    pub attempts: u8,
    pub failure: Option<Failure>,
}
