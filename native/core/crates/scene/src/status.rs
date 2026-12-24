use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::Failure;
use serde_json::{Value, json};

use crate::room::Room;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Crowd {
    #[default]
    Unavailable,
    Syncing,
    Ready(u32),
    Degraded,
}

impl Crowd {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unavailable => "unavailable",
            Self::Syncing => "syncing",
            Self::Ready(_) => "ready",
            Self::Degraded => "degraded",
        }
    }

    pub fn people(self) -> Option<u32> {
        match self {
            Self::Ready(people) => Some(people),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sight {
    pub room: Option<Arc<Room>>,
    pub vrchat_required: bool,
}

impl Sight {
    pub(crate) const NOTHING: Self = Self {
        room: None,
        vrchat_required: true,
    };
}

#[derive(Clone, Debug)]
pub enum Report {
    Room(Sight),
    Screenshot(PathBuf),
    Failed(Failure),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Status {
    pub crowd: Crowd,
    pub following: bool,
    pub processes_seen: Option<bool>,
    pub vrchat_present: Option<bool>,
    pub process_failure: Option<String>,
    pub log_failure: Option<String>,
}

impl Status {
    pub fn output(&self) -> Value {
        json!({
            "owner": "VrchatSceneService",
            "status": self.crowd.as_str(),
            "in_lifecycle": self.following,
            "process_observation_succeeded": self.processes_seen,
            "process_present": self.vrchat_present,
            "observation_diagnostic_id": self.process_failure,
            "file_observation_diagnostic_id": self.log_failure,
        })
    }
}
