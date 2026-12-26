use std::sync::Arc;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Status {
    pub active: bool,
    pub manual: bool,
    pub route: Route,
    pub outgoing_ready: bool,
    pub participants: Vec<Participant>,
    pub fallback_reason: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Route {
    #[default]
    Off,
    Waiting,
    Connecting,
    Direct,
    GameAudio,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Participant {
    pub number: u32,
    pub name: Option<Arc<str>>,
    pub presence: Presence,
    pub color: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Presence {
    Absent,
    Preparing,
    Connected,
}

impl std::fmt::Debug for Participant {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Participant")
            .field("number", &self.number)
            .field("presence", &self.presence)
            .finish_non_exhaustive()
    }
}
