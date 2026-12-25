use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use serde_json::{Value, json};
use uuid::Uuid;

pub const LONGEST_TRANSCRIPT: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Turn {
    pub session: Uuid,
    pub epoch: u64,
    pub number: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Control {
    Talk,
    Listen,
    Translation,
    Captions,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Switches {
    pub talk: Option<bool>,
    pub listen: Option<bool>,
    pub translation: Option<bool>,
    pub captions: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Goal {
    Preset { slot: u8, revision: i64 },
    BothLanguages(&'static str),
    OwnTarget(&'static str),
    PeerSource(&'static str),
    PeerAuto,
    SecondTarget(Option<&'static str>),
    Switch(Control, bool),
    All(Switches),
    Status,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Omission {
    Unsupported,
    Invalid,
    Unclear,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wanted {
    pub goals: Vec<Goal>,
    pub omissions: Vec<Omission>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub turn: Turn,
    pub wanted: Wanted,
}

pub type Reason = Cow<'static, str>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Done {
    Unattempted,
    Applied,
    Noop,
    Skipped,
    Rejected,
    Partial,
    Degraded,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub status: Done,
    pub reason: Option<Reason>,
    pub goals: Vec<GoalReceipt>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoalReceipt {
    pub goal: Goal,
    pub status: Done,
    pub reason: Option<Reason>,
    pub switches: Vec<SwitchReceipt>,
    pub observed: Option<Observed>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwitchReceipt {
    pub control: Control,
    pub on: bool,
    pub status: Done,
    pub reason: Option<Reason>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observed {
    pub preset: Option<u8>,
    pub source: String,
    pub target: String,
    pub controls: Vec<(Control, bool)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Accepted(Wanted),
    Rejected(Reason),
    Unavailable(Reason),
    Cancelled(Reason),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    pub verdict: Verdict,
    pub route: Option<&'static str>,
}

#[derive(Clone, PartialEq, Eq)]
pub struct Said(pub Arc<str>);

impl fmt::Debug for Said {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Said({} characters)", self.0.chars().count())
    }
}

impl fmt::Display for Turn {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}:{}", self.session, self.epoch, self.number)
    }
}

impl Control {
    pub const ALL: [Self; 4] = [Self::Talk, Self::Listen, Self::Translation, Self::Captions];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Talk => "talk",
            Self::Listen => "listen",
            Self::Translation => "translation",
            Self::Captions => "captions",
        }
    }
}

impl Switches {
    pub fn all(on: bool) -> Self {
        Control::ALL
            .into_iter()
            .fold(Self::default(), |switches, control| {
                switches.with(control, Some(on))
            })
    }

    pub fn with(mut self, control: Control, on: Option<bool>) -> Self {
        *match control {
            Control::Talk => &mut self.talk,
            Control::Listen => &mut self.listen,
            Control::Translation => &mut self.translation,
            Control::Captions => &mut self.captions,
        } = on;
        self
    }

    pub fn get(self, control: Control) -> Option<bool> {
        match control {
            Control::Talk => self.talk,
            Control::Listen => self.listen,
            Control::Translation => self.translation,
            Control::Captions => self.captions,
        }
    }
}

impl Goal {
    pub fn intent(self) -> &'static str {
        match self {
            Self::Preset { .. } => "apply_preset",
            Self::BothLanguages(_) => "set_lang_both",
            Self::OwnTarget(_) => "set_self_target",
            Self::PeerSource(_) => "set_peer_source",
            Self::PeerAuto => "set_peer_auto",
            Self::SecondTarget(_) => "set_self_dst2",
            Self::Switch(Control::Talk, _) => "toggle_talk",
            Self::Switch(Control::Listen, _) => "toggle_listen",
            Self::Switch(Control::Translation, _) => "toggle_translation",
            Self::Switch(Control::Captions, _) => "toggle_captions",
            Self::All(_) => "toggle_all",
            Self::Status => "status",
        }
    }

    pub fn switches(self) -> Vec<(Control, bool)> {
        match self {
            Self::Switch(control, on) => vec![(control, on)],
            Self::All(switches) => Control::ALL
                .into_iter()
                .filter_map(|control| Some((control, switches.get(control)?)))
                .collect(),
            _ => Vec::new(),
        }
    }

    pub fn argument(self) -> Value {
        match self {
            Self::Preset { slot, revision } => json!({"slot": slot, "revision": revision}),
            Self::BothLanguages(code) | Self::OwnTarget(code) | Self::PeerSource(code) => {
                code.into()
            }
            Self::SecondTarget(code) => code.into(),
            Self::Switch(_, on) => on.into(),
            Self::All(switches) => Control::ALL
                .into_iter()
                .map(|control| {
                    let wanted = switches.get(control);
                    let wanted = wanted.map_or_else(|| "keep".into(), Value::Bool);
                    (control.as_str().to_owned(), wanted)
                })
                .collect(),
            Self::PeerAuto | Self::Status => Value::Null,
        }
    }

    fn targets(self) -> &'static [&'static str] {
        match self {
            Self::Preset { .. } => &["apply_preset"],
            Self::BothLanguages(_) => &["self", "peer"],
            Self::OwnTarget(_) => &["self"],
            Self::PeerSource(_) | Self::PeerAuto => &["peer"],
            Self::SecondTarget(_) => &["set_self_dst2"],
            Self::Switch(Control::Talk, _) => &["talk"],
            Self::Switch(Control::Listen, _) => &["listen"],
            Self::Switch(Control::Translation, _) => &["translation"],
            Self::Switch(Control::Captions, _) => &["captions"],
            Self::All(_) => &["talk", "listen", "translation", "captions"],
            Self::Status => &["status"],
        }
    }
}

impl Omission {
    pub const ALL: [Self; 3] = [Self::Unsupported, Self::Invalid, Self::Unclear];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported",
            Self::Invalid => "invalid",
            Self::Unclear => "unclear",
        }
    }
}

impl Wanted {
    pub(crate) fn new(goals: Vec<Goal>, omissions: Vec<Omission>) -> Result<Self, &'static str> {
        if goals.is_empty() {
            return Err("no_supported_goal");
        }
        let mut seen = Vec::new();
        for goal in &goals {
            let targets = goal.targets();
            if targets.iter().any(|target| seen.contains(target)) {
                return Err("conflicting_targets");
            }
            seen.extend_from_slice(targets);
        }
        Ok(Self { goals, omissions })
    }

    pub fn to_json(&self) -> Value {
        let goals = self
            .goals
            .iter()
            .map(|goal| json!({"intent": goal.intent(), "argument": goal.argument()}));
        let omissions = self.omissions.iter().map(|omission| omission.as_str());
        json!({
            "goals": goals.collect::<Vec<_>>(),
            "omissions": omissions.collect::<Vec<_>>(),
        })
    }
}

impl Done {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unattempted => "unattempted",
            Self::Applied => "applied",
            Self::Noop => "noop",
            Self::Skipped => "skipped",
            Self::Rejected => "rejected",
            Self::Partial => "partial",
            Self::Degraded => "degraded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn succeeded(self) -> bool {
        matches!(self, Self::Applied | Self::Noop)
    }
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Accepted(_) => "accepted",
            Self::Rejected(_) => "rejected",
            Self::Unavailable(_) => "unavailable",
            Self::Cancelled(_) => "cancelled",
        }
    }

    pub fn reason(&self) -> Option<&Reason> {
        match self {
            Self::Accepted(_) => None,
            Self::Rejected(reason) | Self::Unavailable(reason) | Self::Cancelled(reason) => {
                Some(reason)
            }
        }
    }
}

impl Decision {
    pub fn to_json(&self) -> Value {
        json!({
            "status": self.verdict.as_str(),
            "route": self.route,
            "reason": self.verdict.reason(),
            "settings": match &self.verdict {
                Verdict::Accepted(wanted) => wanted.to_json(),
                _ => Value::Null,
            },
        })
    }
}

pub fn valid_transcript(text: &str) -> bool {
    !text.trim().is_empty() && text.chars().count() <= LONGEST_TRANSCRIPT
}
