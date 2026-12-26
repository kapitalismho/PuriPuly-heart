use serde::Deserialize;
use uuid::Uuid;

const LONGEST_LINE: usize = 4_096;
const VERSION: u64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lack {
    Runtime,
    Tracking,
    Input,
    Neutral,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Undone {
    Brush,
    Outside,
    Tracking,
    Input,
    Limit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Started { clock_ms: i64 },
    Waiting(Lack),
    Rearmed,
    Candidate,
    Admitted,
    Released,
    Cancelled(Undone),
    Lost(Lack),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Frame {
    pub seq: u64,
    pub ms: u64,
    pub epoch: u64,
    pub turn: u64,
    pub kind: Kind,
}

#[derive(Deserialize)]
struct Raw {
    v: u64,
    session: String,
    seq: u64,
    ms: u64,
    epoch: u64,
    turn: u64,
    kind: String,
    reason: Option<String>,
    clock_ms: Option<i64>,
}

impl Lack {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::Tracking => "tracking",
            Self::Input => "input",
            Self::Neutral => "neutral",
        }
    }
}

impl Undone {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Brush => "brush",
            Self::Outside => "outside",
            Self::Tracking => "tracking",
            Self::Input => "input",
            Self::Limit => "limit",
        }
    }
}

fn lack(reason: Option<&str>) -> Option<Lack> {
    [Lack::Runtime, Lack::Tracking, Lack::Input, Lack::Neutral]
        .into_iter()
        .find(|lack| reason == Some(lack.as_str()))
}

fn undone(reason: Option<&str>) -> Option<Undone> {
    [
        Undone::Brush,
        Undone::Outside,
        Undone::Tracking,
        Undone::Input,
        Undone::Limit,
    ]
    .into_iter()
    .find(|undone| reason == Some(undone.as_str()))
}

pub fn read(line: &str, session: Uuid) -> Result<Frame, &'static str> {
    if line.len() >= LONGEST_LINE {
        return Err("invalid_frame");
    }
    let raw: Raw = serde_json::from_str(line).map_err(|_| "invalid_frame")?;
    if raw.v != VERSION {
        return Err("protocol_version");
    }
    if Uuid::parse_str(&raw.session) != Ok(session) {
        return Err("session_mismatch");
    }
    let reason = raw.reason.as_deref();
    let kind = match (raw.kind.as_str(), reason) {
        ("started", None) => Kind::Started {
            clock_ms: raw
                .clock_ms
                .filter(|clock| i128::from(*clock) >= i128::from(raw.ms))
                .ok_or("invalid_clock")?,
        },
        ("waiting", _) => Kind::Waiting(lack(reason).ok_or("invalid_transition")?),
        ("rearmed", None) => Kind::Rearmed,
        ("candidate", None) => Kind::Candidate,
        ("admitted", None) => Kind::Admitted,
        ("released", None) => Kind::Released,
        ("cancelled", _) => Kind::Cancelled(undone(reason).ok_or("invalid_transition")?),
        ("lost", _) => Kind::Lost(
            lack(reason)
                .filter(|lack| *lack != Lack::Neutral)
                .ok_or("invalid_transition")?,
        ),
        _ => return Err("invalid_transition"),
    };
    if raw.clock_ms.is_some() && !matches!(kind, Kind::Started { .. }) {
        return Err("invalid_clock");
    }
    Ok(Frame {
        seq: raw.seq,
        ms: raw.ms,
        epoch: raw.epoch,
        turn: raw.turn,
        kind,
    })
}
