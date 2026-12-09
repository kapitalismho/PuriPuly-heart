use std::io::{self, Write};

use puripuly_heart_voice_input::{
    gesture::{Continuity, Gesture, Interruption, Kind, Reason}, NEUTRAL,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unavailable {
    Runtime,
    Input,
    Tracking,
    Neutral,
}

impl Unavailable {
    fn name(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::Input => "input",
            Self::Tracking => "tracking",
            Self::Neutral => "neutral",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transition {
    Started { clock_ms: u64 },
    Waiting(Unavailable),
    Lost(Unavailable),
    Gesture(Kind),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    seq: u64,
    ms: u64,
    epoch: u64,
    turn: u64,
    transition: Transition,
}

impl Row {
    pub fn write(&self, out: &mut impl Write, session: &str) -> io::Result<()> {
        let (kind, reason) = match self.transition {
            Transition::Started { .. } => ("started", None),
            Transition::Waiting(reason) => ("waiting", Some(reason.name())),
            Transition::Lost(reason) => ("lost", Some(reason.name())),
            Transition::Gesture(Kind::Rearmed) => ("rearmed", None),
            Transition::Gesture(Kind::Candidate) => ("candidate", None),
            Transition::Gesture(Kind::Admitted) => ("admitted", None),
            Transition::Gesture(Kind::Released) => ("released", None),
            Transition::Gesture(Kind::Cancelled(reason)) => ("cancelled", Some(match reason {
                Reason::Brush => "brush", Reason::Outside => "outside", Reason::Tracking => "tracking",
                Reason::Input => "input", Reason::Limit => "limit",
            })),
        };
        write!(out, "{{\"v\":1,\"session\":\"{session}\",\"seq\":{},\"ms\":{},\"epoch\":{},\"turn\":{},\"kind\":\"{kind}\"", self.seq, self.ms, self.epoch, self.turn)?;
        if let Transition::Started { clock_ms } = self.transition {
            write!(out, ",\"clock_ms\":{clock_ms}")?;
        }
        if let Some(reason) = reason { write!(out, ",\"reason\":\"{reason}\"")?; }
        writeln!(out, "}}")?;
        out.flush()
    }
}

struct Emitter<F> {
    seq: u64,
    send: F,
}

impl<F: FnMut(Row) -> io::Result<()>> Emitter<F> {
    fn emit(&mut self, ms: u64, epoch: u64, turn: u64, transition: Transition) -> io::Result<()> {
        self.seq += 1;
        (self.send)(Row { seq: self.seq, ms, epoch, turn, transition })
    }
}

pub struct Stream<F> {
    out: Emitter<F>,
    epoch: u64,
    continuity: Continuity,
    wait: Option<Unavailable>,
    last_rearmed: Option<u64>,
    gesture: Gesture,
}

impl<F: FnMut(Row) -> io::Result<()>> Stream<F> {
    pub fn start(ms: u64, clock_ms: u64, send: F) -> io::Result<Self> {
        let mut out = Emitter { seq: 0, send };
        out.emit(ms, 0, 0, Transition::Started { clock_ms })?;
        Ok(Self { out, epoch: 0, continuity: Continuity::default(), wait: None,
            last_rearmed: None, gesture: Gesture::default() })
    }

    pub fn observing(&self) -> bool { self.continuity.observing() }

    pub fn unavailable(&mut self, ms: u64, reason: Unavailable) -> io::Result<()> {
        if self.continuity.retire() {
            if let Some(event) = self.gesture.interrupt(if reason == Unavailable::Tracking { Reason::Tracking } else { Reason::Input }) {
                self.out.emit(ms, self.epoch, event.turn, Transition::Gesture(event.kind))?;
            }
            self.out.emit(ms, self.epoch, 0, Transition::Lost(reason))?;
            self.last_rearmed = None;
        } else if self.wait != Some(reason) {
            self.out.emit(ms, 0, 0, Transition::Waiting(reason))?;
        }
        self.wait = Some(reason);
        Ok(())
    }

    pub fn sample(&mut self, ms: u64, buttons: (bool, bool), distance: Option<f32>) -> io::Result<()> {
        let distance = distance.filter(|d| d.is_finite() && *d >= 0.0);
        if let Some(interruption) = self.continuity.interruption(ms) {
            self.unavailable(ms, match interruption {
                Interruption::SamplingGap => Unavailable::Input,
                Interruption::TrackingExpired => Unavailable::Tracking,
            })?;
        }
        if !self.observing() {
            if distance.is_none() { return self.unavailable(ms, Unavailable::Tracking); }
            if buttons != NEUTRAL { return self.unavailable(ms, Unavailable::Neutral); }
            self.epoch += 1;
            self.wait = None;
        }
        self.continuity.record(ms, distance.is_some());
        let mut result = Ok(());
        self.gesture.observe(ms, Some(buttons), distance, |event| {
            if event.kind == Kind::Rearmed && self.last_rearmed.replace(event.turn) == Some(event.turn) { return; }
            if result.is_ok() {
                result = self.out.emit(ms, self.epoch, event.turn, Transition::Gesture(event.kind));
            }
        });
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Kind::{Admitted, Cancelled, Candidate, Rearmed, Released};
    use Transition::{Gesture as Action, Lost, Started, Waiting};

    #[test]
    fn gap_retires_before_release_and_held_reentry_cannot_replay() {
        let near = Some(0.05);
        let held = (true, true);
        let mut actual = Vec::new();
        let mut stream = Stream::start(0, 7000, |row| {
            assert_eq!(row.seq, actual.len() as u64 + 1);
            actual.push((row.ms, row.epoch, row.turn, row.transition));
            Ok(())
        }).unwrap();
        stream.unavailable(1, Unavailable::Runtime).unwrap();
        stream.unavailable(1001, Unavailable::Runtime).unwrap();
        for (ms, buttons, distance) in [
            (2000, NEUTRAL, near), (2020, held, Some(0.5)), (2040, held, near), (2060, NEUTRAL, near),
            (2080, held, near), (2180, held, near), (2230, held, near), (2350, (true, false), near),
            (2370, held, near), (2390, NEUTRAL, near), (2410, held, near), (2510, held, near),
            (2560, held, near), (2580, NEUTRAL, near), (2600, held, Some(0.5)), (2620, NEUTRAL, near),
        ] { stream.sample(ms, buttons, distance).unwrap(); }
        assert_eq!(actual, [
            (0, 0, 0, Started { clock_ms: 7000 }), (1, 0, 0, Waiting(Unavailable::Runtime)), (2000, 1, 0, Action(Rearmed)),
            (2080, 1, 1, Action(Candidate)), (2230, 1, 1, Action(Admitted)),
            (2350, 1, 1, Action(Cancelled(Reason::Input))), (2350, 1, 0, Lost(Unavailable::Input)),
            (2350, 0, 0, Waiting(Unavailable::Neutral)), (2390, 2, 0, Action(Rearmed)),
            (2410, 2, 1, Action(Candidate)), (2560, 2, 1, Action(Admitted)),
            (2580, 2, 1, Action(Released)), (2580, 2, 1, Action(Rearmed)),
        ]);
    }

    #[test]
    fn recovered_pose_at_expiry_cancels_before_opening_next_epoch() {
        let mut rows = Vec::new();
        let mut stream = Stream::start(0, 8000, |r| { rows.push((r.epoch, r.turn, r.transition)); Ok(()) }).unwrap();
        let near = Some(0.1);
        for (ms, buttons, distance) in [(10, NEUTRAL, near), (20, (true, true), near), (120, (true, true), near),
            (170, (true, true), near), (190, (true, true), None), (290, (true, true), None),
            (390, (true, true), None), (440, NEUTRAL, near)] { stream.sample(ms, buttons, distance).unwrap(); }
        assert_eq!(rows, [(0, 0, Started { clock_ms: 8000 }), (1, 0, Action(Rearmed)), (1, 1, Action(Candidate)),
            (1, 1, Action(Admitted)), (1, 1, Action(Cancelled(Reason::Tracking))),
            (1, 0, Lost(Unavailable::Tracking)), (2, 0, Action(Rearmed))]);
    }
}
