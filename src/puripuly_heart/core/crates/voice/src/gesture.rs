use puripuly_base::Time;
use puripuly_settings::Hand;
use uuid::Uuid;

use crate::plan::{Reason, Turn};
use crate::status::LastGesture;
use crate::wire::{Frame, Kind};

pub const HOLD_MS: u64 = 6_000;
pub const GRACE_MS: u64 = 250;
const CLOCK_ROUNDING_MS: i64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Starting,
    Started,
    Waiting,
    Rearmed,
    Candidate,
    Admitted,
    Released,
    Cancelled,
    Lost,
    Failed,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Started => "started",
            Self::Waiting => "waiting",
            Self::Rearmed => "rearmed",
            Self::Candidate => "candidate",
            Self::Admitted => "admitted",
            Self::Released => "released",
            Self::Cancelled => "cancelled",
            Self::Lost => "lost",
            Self::Failed => "failed",
        }
    }

    fn holding(self) -> bool {
        matches!(self, Self::Candidate | Self::Admitted)
    }

    fn unconnected(self) -> bool {
        matches!(self, Self::Started | Self::Waiting | Self::Lost)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Session {
    pub id: Uuid,
    pub hand: Hand,
    pub stage: Stage,
    pub reason: Option<Reason>,
    pub seq: u64,
    pub ms: u64,
    pub epoch: u64,
    pub turn: u64,
    pub running: bool,
    pub connected: bool,
    pub ready: bool,
    pub microphone_since: Option<Time>,
    clock_origin: i64,
    last_epoch: u64,
    held_since_ms: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gesture {
    Rearmed,
    Candidate,
    Admitted,
    Released { complete: bool },
    Cancelled(&'static str),
    Lost(&'static str),
}

impl Session {
    pub fn new(id: Uuid, hand: Hand) -> Self {
        Self {
            id,
            hand,
            stage: Stage::Starting,
            reason: None,
            seq: 0,
            ms: 0,
            epoch: 0,
            turn: 0,
            running: false,
            connected: false,
            ready: false,
            microphone_since: None,
            clock_origin: 0,
            last_epoch: 0,
            held_since_ms: 0,
        }
    }

    pub fn current(&self) -> Turn {
        Turn {
            session: self.id,
            epoch: self.epoch,
            number: self.turn,
        }
    }

    pub fn failed(&self) -> bool {
        self.stage == Stage::Failed
    }

    fn at(&self, ms: u64) -> i64 {
        self.clock_origin.saturating_add_unsigned(ms)
    }

    pub fn overdue_at(&self) -> Option<Time> {
        let limit = self.at(self.held_since_ms + HOLD_MS + GRACE_MS);
        self.stage
            .holding()
            .then_some(Time(limit.max(0).unsigned_abs()))
    }

    pub fn fail(&mut self, reason: Reason) {
        self.stage = Stage::Failed;
        self.reason = Some(reason);
        self.running = false;
        self.connected = false;
        self.ready = false;
        self.microphone_since = None;
    }

    pub fn microphone(&mut self, since: Option<Time>) {
        self.microphone_since = match (since, self.microphone_since) {
            (Some(_), Some(earlier)) => Some(earlier),
            (since, _) => since.filter(|_| self.stage.holding()),
        };
        self.ready = self.stage == Stage::Admitted && self.microphone_since.is_some();
    }

    fn allows(&self, frame: &Frame) -> bool {
        let Frame { epoch, turn, .. } = *frame;
        let same_epoch = self.connected && epoch == self.epoch;
        let same_turn = same_epoch && turn == self.turn;
        match frame.kind {
            Kind::Started { .. } => self.stage == Stage::Starting && (epoch, turn) == (0, 0),
            Kind::Waiting(_) => self.stage.unconnected() && (epoch, turn) == (0, 0),
            Kind::Rearmed => {
                self.opens(frame)
                    || same_turn && matches!(self.stage, Stage::Released | Stage::Cancelled)
            }
            Kind::Candidate => {
                self.stage == Stage::Rearmed && epoch == self.epoch && turn == self.turn + 1
            }
            Kind::Admitted => same_turn && self.stage == Stage::Candidate,
            Kind::Released => same_turn && self.stage == Stage::Admitted,
            Kind::Cancelled(undone) => {
                let brushed = undone == crate::wire::Undone::Brush;
                same_turn && self.stage.holding() && (!brushed || self.stage == Stage::Candidate)
            }
            Kind::Lost(_) => same_epoch && turn == 0,
        }
    }

    fn opens(&self, frame: &Frame) -> bool {
        self.stage.unconnected() && frame.epoch == self.last_epoch + 1 && frame.turn == 0
    }

    pub fn accept(&mut self, now: Time, frame: Frame) -> Result<Option<Gesture>, &'static str> {
        if frame.seq != self.seq + 1 {
            return Err("sequence_gap");
        }
        if frame.ms < self.ms {
            return Err("time_regressed");
        }
        if !self.allows(&frame) {
            return Err("invalid_transition");
        }
        if let Kind::Started { clock_ms } = frame.kind {
            self.clock_origin = clock_ms.saturating_sub_unsigned(frame.ms);
        }
        let lag = i64::try_from(now.0).unwrap_or(i64::MAX) - self.at(frame.ms);
        if lag < -CLOCK_ROUNDING_MS {
            return Err("invalid_clock");
        }
        let gesture = matches!(
            frame.kind,
            Kind::Candidate | Kind::Admitted | Kind::Released
        );
        if matches!(frame.kind, Kind::Admitted | Kind::Released)
            && frame.ms - self.held_since_ms >= HOLD_MS
        {
            return Err("turn_timeout");
        }
        if gesture && lag > GRACE_MS as i64 {
            return Err("stale_input");
        }
        if self.opens(&frame) && frame.kind == Kind::Rearmed {
            self.last_epoch = frame.epoch;
            self.connected = true;
        }
        let happened = now.0.saturating_sub(lag.max(0).unsigned_abs());
        let complete = self.ready
            && self
                .microphone_since
                .is_some_and(|since| since.0 <= happened);
        (self.seq, self.ms) = (frame.seq, frame.ms);
        (self.epoch, self.turn) = (frame.epoch, frame.turn);
        self.reason = None;
        if frame.kind != Kind::Admitted {
            self.microphone_since = None;
            self.ready = false;
        }
        let gesture = match frame.kind {
            Kind::Started { .. } => {
                self.stage = Stage::Started;
                self.running = true;
                return Ok(None);
            }
            Kind::Waiting(lack) => {
                self.stage = Stage::Waiting;
                self.reason = Some(lack.as_str().into());
                return Ok(None);
            }
            Kind::Rearmed => {
                self.stage = Stage::Rearmed;
                Gesture::Rearmed
            }
            Kind::Candidate => {
                self.stage = Stage::Candidate;
                self.held_since_ms = frame.ms;
                Gesture::Candidate
            }
            Kind::Admitted => {
                self.stage = Stage::Admitted;
                self.ready = self.microphone_since.is_some();
                Gesture::Admitted
            }
            Kind::Released => {
                self.stage = Stage::Released;
                Gesture::Released { complete }
            }
            Kind::Cancelled(undone) => {
                self.stage = Stage::Cancelled;
                self.reason = Some(undone.as_str().into());
                Gesture::Cancelled(undone.as_str())
            }
            Kind::Lost(lack) => {
                self.stage = Stage::Lost;
                self.connected = false;
                self.reason = Some(lack.as_str().into());
                Gesture::Lost(lack.as_str())
            }
        };
        Ok(Some(gesture))
    }

    pub fn noted(&self, kind: &'static str, reason: Option<Reason>, can_seal: bool) -> LastGesture {
        LastGesture {
            kind,
            turn: self.current(),
            seq: self.seq,
            ms: self.ms,
            reason,
            can_seal,
        }
    }
}
