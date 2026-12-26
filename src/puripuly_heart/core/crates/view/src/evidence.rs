use std::collections::{BTreeMap, BTreeSet};

use puripuly_messages::{Message, Verification};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Evidence {
    pub devices: Devices,
    pub keys: Keys,
    pub managed: ManagedKeys,
    pub accounts: SignedIn,
    pub models: Vec<ModelState>,
    pub extensions: Option<Vec<Extension>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Devices {
    pub host_apis: Vec<String>,
    pub microphones: Vec<Microphone>,
    pub loopback: Vec<LoopbackTarget>,
    pub recognition_gpus: Option<Vec<Gpu>>,
    pub translation_gpus: Option<Vec<Gpu>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Microphone {
    pub name: String,
    pub host_api: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopbackTarget {
    pub value: String,
    pub name: LoopbackName,
    pub selectable: bool,
    pub count: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopbackName {
    Known(&'static str),
    Plain(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpu {
    pub id: String,
    pub name: String,
    pub backend: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Keys {
    pub stored: BTreeMap<String, Stored>,
    pub environment: BTreeSet<String>,
    pub checks: BTreeMap<String, KeyCheck>,
    pub replacing: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stored {
    Present,
    Unreadable,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KeyCheck {
    pub state: Verification,
    pub message: Option<Message>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ManagedKeys {
    pub discord: ManagedKey,
    pub qq: ManagedKey,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ManagedKey {
    #[default]
    Missing,
    Ready,
    Conflict,
    Unreadable,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SignedIn {
    pub chatgpt: Option<bool>,
    pub managed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extension {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub fingerprint: String,
    pub secrets: Vec<ExtensionSecret>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtensionSecret {
    pub key: String,
    pub label: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelAsset {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub purpose: ModelPurpose,
    pub size_bytes: u64,
    pub importable: bool,
    pub required_files: &'static [&'static str],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelPurpose {
    Recognition,
    Translation,
    Reading,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelState {
    pub asset: ModelAsset,
    pub status: ModelStatus,
    pub progress_percent: Option<u8>,
    pub failure: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelStatus {
    Unchecked,
    Missing,
    Invalid,
    Installed,
    Downloading,
    Importing,
    Deleting,
}

impl ModelStatus {
    pub fn busy(self) -> bool {
        matches!(self, Self::Downloading | Self::Importing | Self::Deleting)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unchecked | Self::Missing => "missing",
            Self::Invalid => "invalid",
            Self::Installed => "installed",
            Self::Downloading => "downloading",
            Self::Importing => "importing",
            Self::Deleting => "deleting",
        }
    }
}

impl Keys {
    pub fn readable(&self) -> bool {
        !self
            .stored
            .values()
            .any(|stored| *stored == Stored::Unreadable)
    }

    pub fn stored(&self, key: &str) -> bool {
        self.readable() && self.stored.get(key) == Some(&Stored::Present)
    }

    pub fn rejected(&self, key: &str) -> bool {
        self.checks
            .get(key)
            .is_some_and(|found| found.state == Verification::Failed)
    }
}

impl ModelPurpose {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Recognition => "asr",
            Self::Translation => "translation",
            Self::Reading => "reading",
        }
    }
}
