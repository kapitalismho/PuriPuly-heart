use std::sync::Arc;

use crate::Time;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VoiceId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VoiceEnd {
    Complete,
    Nothing,
    Stopped,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Voiced {
    Began {
        voice: VoiceId,
        continues: Option<VoiceId>,
        source: Arc<str>,
        targets: Arc<[Arc<str>]>,
        at: Time,
    },
    Text {
        voice: VoiceId,
        source: Arc<str>,
        translations: Arc<[Arc<str>]>,
        at: Time,
    },
    Ended {
        voice: VoiceId,
        end: VoiceEnd,
        at: Time,
    },
}
