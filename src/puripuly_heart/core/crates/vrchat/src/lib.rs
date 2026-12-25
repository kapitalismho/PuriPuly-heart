mod chatbox;
mod controls;
mod discovery;
mod format;
mod owner;
mod parameters;
mod presence;
mod query;
mod status;
mod wire;
mod wrap;

pub use chatbox::{ChatboxSettings, OwnTurn, TypingReason};
pub use controls::Ticket;
pub use format::{
    DEFAULT_CUSTOM_FORMAT, DEFAULT_SOURCE_FORMAT, MAX_FORMAT_CHARS, valid_source_format,
};
pub use owner::{ConnectionSettings, Incident, VrchatEvent, VrchatHandle};
pub use parameters::{
    AvatarState, Control, LanguageId, Parameter, PresetSlot, RecognizerId, TranslatorId, Value,
    Wish,
};
pub use presence::{VRCHAT_PROCESS, running};
pub use status::{
    Availability, ConnectionMode, DestinationSource, ListenerObservation, ListenerStatus,
    Observation, Rediscovery, RediscoveryOutcome, RediscoveryReason, Remote, Status, Unpublished,
};

#[doc(hidden)]
pub mod machine {
    pub use crate::chatbox::{Chatbox, Effect, Event, PAGE_INTERVAL_MS};
    pub use crate::controls::{ControlEvent, Controls, PATIENCE_MS};
    pub use crate::format::{Retention, compose, retention, stack};
    pub use crate::query::respond;
    pub use crate::wire::{Incoming, chatbox_packet, incoming, parameter_packet, typing_packet};
    pub use crate::wrap::{pages, slices};
}
