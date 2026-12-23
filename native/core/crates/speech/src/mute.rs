use puripuly_base::Time;

pub const GRACE_MS: u64 = 1_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mute {
    Unknown { since: Time },
    Muted { from: Time },
    Open,
}

impl Mute {
    pub fn closes(self, now: Time, at_once: bool) -> bool {
        match self {
            Self::Unknown { since } => now < since.after(GRACE_MS),
            Self::Muted { from } => at_once || now >= from,
            Self::Open => false,
        }
    }
}
