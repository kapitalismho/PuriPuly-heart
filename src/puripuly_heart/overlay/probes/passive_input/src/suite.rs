use super::gesture::{Event, Kind, Reason, ENTRY_M, EXIT_M};
use std::io::{self, Write};

const DWELL_MS: u64 = super::DWELL.as_millis() as u64;

pub const CASES: [&str; 6] = [
    "ordered_release",
    "brush",
    "exit_cancel",
    "rearmed_release",
    "held_entry",
    "hold_limit",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    OrderedRelease,
    Brush,
    ExitCancel,
    RearmedRelease,
    HeldEntry,
    HoldLimit,
}

#[derive(Clone, Copy)]
struct Proof {
    epoch: u64,
    turn: Option<u64>,
    start_ms: u64,
    end_ms: u64,
    near_m: f32,
    far_m: f32,
    after_cancel: Option<u64>,
}

#[derive(Default)]
enum Lead {
    #[default]
    NeedsNeutral,
    Neutral,
    TriggerOnly(u64),
    Other,
}

#[derive(Clone, Copy)]
enum Phase {
    HeldOutsideEntry,
    Candidate,
    Admitted,
    HeldAfterExit,
    Released(u64),
    Finished(Case),
}

struct Trial {
    proof: Proof,
    phase: Phase,
    ordered: bool,
    chord_broken: bool,
}

impl Trial {
    fn start(
        epoch: u64,
        ms: u64,
        distance: f32,
        events: &[Event],
        ordered: bool,
    ) -> Option<Self> {
        let (turn, phase) = match events {
            [Event { turn, kind: Kind::Candidate }] if distance <= ENTRY_M => {
                (Some(*turn), Phase::Candidate)
            }
            [] if distance > ENTRY_M => (None, Phase::HeldOutsideEntry),
            _ => return None,
        };
        Some(Self {
            proof: Proof {
                epoch,
                turn,
                start_ms: ms,
                end_ms: ms,
                near_m: distance,
                far_m: distance,
                after_cancel: None,
            },
            phase,
            ordered,
            chord_broken: false,
        })
    }

    fn advance(
        &mut self,
        ms: u64,
        buttons: (bool, bool),
        distance: f32,
        events: &[Event],
    ) -> Result<Option<Case>, ()> {
        let chord = buttons == (true, true);
        let up = buttons == (false, false);
        if self.chord_broken && chord {
            return Err(());
        }
        self.chord_broken |= !chord;
        if chord {
            self.proof.near_m = self.proof.near_m.min(distance);
            self.proof.far_m = self.proof.far_m.max(distance);
        } else if !up && buttons != (false, true) {
            self.ordered = false;
        }
        let previous_ms = self.proof.end_ms;
        self.proof.end_ms = ms;

        let (events, rearmed) = match events {
            [events @ .., Event { turn, kind: Kind::Rearmed }] if up => {
                if self.proof.turn.is_some_and(|id| id != *turn) {
                    return Err(());
                }
                (events, true)
            }
            events => (events, false),
        };
        let kind = match events {
            [] => None,
            [e] if Some(e.turn) == self.proof.turn => Some(e.kind),
            _ => return Err(()),
        };
        self.phase = match (self.phase, kind) {
            (Phase::HeldOutsideEntry, None) if chord && distance <= ENTRY_M => {
                Phase::Finished(Case::HeldEntry)
            }
            (Phase::HeldAfterExit, None) if chord && distance <= ENTRY_M => {
                Phase::Finished(Case::ExitCancel)
            }
            (phase @ (Phase::HeldOutsideEntry | Phase::HeldAfterExit), None) if chord => phase,
            (phase @ (Phase::Candidate | Phase::Admitted), None) if chord && distance <= EXIT_M => phase,
            (Phase::Candidate, Some(Kind::Admitted)) if chord && distance <= EXIT_M => {
                Phase::Admitted
            }
            (Phase::Candidate, Some(Kind::Cancelled(Reason::Brush)))
                if !chord && distance <= EXIT_M => {
                Phase::Finished(Case::Brush)
            }
            (Phase::Admitted, Some(Kind::Cancelled(Reason::Outside))) if chord && distance > EXIT_M => {
                Phase::HeldAfterExit
            }
            (Phase::Admitted, Some(Kind::Cancelled(Reason::Limit)))
                if chord && distance <= EXIT_M && ms - self.proof.start_ms >= 6_000 => {
                Phase::Finished(Case::HoldLimit)
            }
            (Phase::Admitted, Some(Kind::Released)) if !chord && distance <= EXIT_M => {
                self.ordered &= buttons == (false, true);
                Phase::Released(ms)
            }
            (phase @ (Phase::Finished(_) | Phase::Released(_)), None) => phase,
            _ => return Err(()),
        };
        Ok(match self.phase {
            Phase::Released(_) if kind == Some(Kind::Released) => Some(Case::RearmedRelease),
            Phase::Released(since) if self.ordered && rearmed && previous_ms - since >= DWELL_MS => {
                Some(Case::OrderedRelease)
            }
            Phase::Finished(case) if up && (rearmed || case == Case::HeldEntry) => Some(case),
            _ => None,
        })
    }
}

#[derive(Default)]
pub struct Suite {
    epoch: Option<u64>,
    lead: Lead,
    last_nonchord_ms: u64,
    trial: Option<Trial>,
    rearmed_after_exit: Option<u64>,
    evidence: [Option<Proof>; CASES.len()],
    mask: u8,
}

impl Suite {
    fn interrupt(&mut self) {
        self.lead = Lead::NeedsNeutral;
        self.trial = None;
        self.rearmed_after_exit = None;
    }

    fn record(&mut self, case: Case, proof: Proof) {
        let index = case as usize;
        self.evidence[index].get_or_insert(proof);
        self.mask |= 1 << index;
    }

    pub fn sample(
        &mut self,
        epoch: u64,
        ms: u64,
        buttons: Option<(bool, bool)>,
        distance_m: Option<f32>,
        events: &[Event],
    ) {
        if self.epoch != Some(epoch) {
            self.interrupt();
            self.epoch = Some(epoch);
        }
        let (Some(buttons), Some(distance)) = (buttons, distance_m.filter(|d| d.is_finite() && *d >= 0.0)) else {
            self.interrupt();
            return;
        };
        let up = buttons == (false, false);
        if let Some(trial) = &mut self.trial {
            match trial.advance(ms, buttons, distance, events) {
                Ok(Some(Case::RearmedRelease)) => {
                    let mut proof = trial.proof;
                    if let (Some(previous), Some(turn)) = (self.rearmed_after_exit, proof.turn) {
                        if turn > previous {
                            proof.after_cancel = Some(previous);
                            self.record(Case::RearmedRelease, proof);
                        }
                    }
                }
                Ok(Some(Case::ExitCancel)) => {
                    let proof = trial.proof;
                    self.rearmed_after_exit = proof.turn;
                    self.record(Case::ExitCancel, proof);
                }
                Ok(Some(case)) => {
                    let proof = trial.proof;
                    self.record(case, proof);
                }
                Ok(None) => (),
                Err(()) => self.trial = None,
            }
        } else if buttons == (true, true) && !matches!(self.lead, Lead::NeedsNeutral) {
            self.trial = Trial::start(
                epoch,
                ms,
                distance,
                events,
                matches!(self.lead, Lead::TriggerOnly(since) if self.last_nonchord_ms - since >= DWELL_MS),
            );
            self.lead = Lead::NeedsNeutral;
        } else if !up && !matches!(self.lead, Lead::NeedsNeutral) {
            self.lead = if !events.is_empty() {
                Lead::NeedsNeutral
            } else if buttons == (true, false) {
                match self.lead {
                    Lead::Neutral => Lead::TriggerOnly(ms),
                    Lead::TriggerOnly(since) => Lead::TriggerOnly(since),
                    _ => Lead::Other,
                }
            } else {
                Lead::Other
            };
        }
        if buttons != (true, true) {
            self.last_nonchord_ms = ms;
        }
        if up {
            self.trial = None;
            self.lead = Lead::Neutral;
        }
    }

    pub fn mask(&self) -> u8 {
        self.mask
    }

    pub fn complete(&self) -> bool {
        self.mask() == (1 << CASES.len()) - 1
    }

    pub fn report(&self, out: &mut impl Write) -> io::Result<()> {
        for (id, evidence) in CASES.iter().zip(&self.evidence) {
            match evidence {
                Some(p) => {
                    write!(out, "case={id} status=observed epoch={} start_ms={} end_ms={} chord_near_m={:.3} chord_far_m={:.3}", p.epoch, p.start_ms, p.end_ms, p.near_m, p.far_m)?;
                    if let Some(turn) = p.turn {
                        write!(out, " turn={turn}")?;
                    }
                    if let Some(turn) = p.after_cancel {
                        write!(out, " after_cancel_turn={turn}")?;
                    }
                    writeln!(out)?;
                }
                None => writeln!(out, "case={id} status=missing")?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Kind::{Admitted, Cancelled, Candidate, Rearmed, Released};

    const UP: (bool, bool) = (false, false);
    const TRIGGER: (bool, bool) = (true, false);
    const GRIP: (bool, bool) = (false, true);
    const BOTH: (bool, bool) = (true, true);
    const FAR: f32 = EXIT_M + 0.01;

    #[derive(Default)]
    struct Feed {
        suite: Suite,
        epoch: u64,
        ms: u64,
    }

    impl Feed {
        fn send<const N: usize>(&mut self, dt: u64, buttons: (bool, bool), d: f32, turn: u64, kinds: [Kind; N]) {
            self.ms += dt;
            self.suite.sample(
                self.epoch, self.ms, Some(buttons), Some(d),
                &kinds.map(|kind| Event { turn, kind }),
            );
        }

        fn neutral(&mut self) {
            self.send(20, UP, ENTRY_M, 0, []);
        }

        fn admit(&mut self, turn: u64) {
            self.send(20, BOTH, ENTRY_M, turn, [Candidate]);
            self.send(150, BOTH, ENTRY_M, turn, [Admitted]);
        }

        fn dwell<const N: usize>(&mut self, buttons: (bool, bool), turn: u64, kinds: [Kind; N]) {
            self.send(20, buttons, ENTRY_M, turn, kinds);
            self.send(80, buttons, ENTRY_M, turn, []);
        }

        fn normal(&mut self, turn: u64) {
            self.dwell(TRIGGER, turn, []);
            self.admit(turn);
            self.dwell(GRIP, turn, [Released]);
            self.send(20, UP, ENTRY_M, turn, [Rearmed]);
        }

        fn exit(&mut self, turn: u64, cancel_m: f32, back_m: f32) {
            self.admit(turn);
            self.send(20, BOTH, cancel_m, turn, [Cancelled(Reason::Outside)]);
            self.send(20, BOTH, back_m, turn, []);
            self.send(20, UP, ENTRY_M, turn, [Rearmed]);
        }

        fn interrupt(&mut self, how: u8) {
            self.ms += 20;
            match how {
                0 => self.suite.sample(self.epoch, self.ms, None, Some(ENTRY_M), &[]),
                1 => self.suite.sample(self.epoch, self.ms, Some(BOTH), None, &[]),
                _ => self.epoch += 1,
            }
        }

        fn report(&self) -> String {
            let mut bytes = Vec::new();
            self.suite.report(&mut bytes).unwrap();
            String::from_utf8(bytes).unwrap()
        }
    }

    #[test]
    fn six_uninterrupted_exercises_include_a_distinct_rearmed_turn() {
        let mut f = Feed::default();
        let mut gesture = super::super::gesture::Gesture::default();
        let mut events = Vec::new();
        for (samples, buttons, d, mask) in [
            (1, UP, ENTRY_M, 0),
            (5, TRIGGER, ENTRY_M, 0),
            (11, BOTH, ENTRY_M, 0),
            (5, GRIP, ENTRY_M, 0),
            (1, UP, ENTRY_M, 1),
            (4, BOTH, ENTRY_M, 1),
            (1, UP, ENTRY_M, 3),
            (10, BOTH, ENTRY_M, 3),
            (2, BOTH, FAR, 3),
            (2, BOTH, ENTRY_M, 3),
            (1, UP, ENTRY_M, 7),
            (10, BOTH, ENTRY_M, 7),
            (1, UP, ENTRY_M, 15),
            (2, BOTH, ENTRY_M + 0.01, 15),
            (2, BOTH, ENTRY_M, 15),
            (1, GRIP, ENTRY_M, 15),
            (1, UP, ENTRY_M, 31),
            (305, BOTH, ENTRY_M, 31),
            (2, GRIP, ENTRY_M, 31),
            (1, UP, ENTRY_M, 63),
        ] {
            for _ in 0..samples {
                f.ms += 20;
                events.clear();
                gesture.observe(f.ms, Some(buttons), Some(d), |e| events.push(e));
                f.suite.sample(f.epoch, f.ms, Some(buttons), Some(d), &events);
            }
            assert_eq!(f.suite.mask(), mask, "at {} ms", f.ms);
        }
        assert!(f.suite.complete());
        let report = f.report();
        for id in CASES {
            assert!(report.contains(&format!("case={id} status=observed ")), "{report}");
        }
        assert!(report.contains("turn=4 after_cancel_turn=3"));
    }

    #[test]
    fn brush_needs_cancellation_before_admission_and_same_turn_full_rearm() {
        let mut f = Feed::default();
        for (turn, admit, release, rearm, interrupted, expected) in [
            (1, true, Released, 1, false, false),
            (2, false, Cancelled(Reason::Input), 2, false, false),
            (3, false, Cancelled(Reason::Brush), 4, false, false),
            (5, false, Cancelled(Reason::Brush), 5, true, false),
            (6, false, Cancelled(Reason::Brush), 6, false, true),
        ] {
            f.neutral();
            f.send(20, BOTH, ENTRY_M, turn, [Candidate]);
            for _ in 0..7 {
                f.send(20, BOTH, ENTRY_M, turn, []);
            }
            if admit {
                f.send(20, BOTH, ENTRY_M, turn, [Admitted]);
            }
            f.send(23, GRIP, ENTRY_M, turn, [release]);
            assert_eq!(f.suite.mask(), 0);
            if interrupted {
                f.interrupt(0);
            }
            f.send(20, UP, ENTRY_M, rearm, [Rearmed]);
            assert_eq!(f.suite.mask(), if expected { 0b10 } else { 0 });
        }
        f.normal(7);
        assert_eq!(f.suite.mask(), 0b11);
    }

    #[test]
    fn interruption_discards_unfinished_work_but_keeps_completed_cases() {
        for how in 0..3 {
            for after_full_release in [false, true] {
                let mut f = Feed::default();
                f.neutral();
                f.send(20, BOTH, ENTRY_M, 1, [Candidate]);
                f.send(60, UP, ENTRY_M, 1, [Cancelled(Reason::Brush), Rearmed]);
                f.admit(2);
                f.send(20, BOTH, FAR, 2, [Cancelled(Reason::Outside)]);
                if after_full_release {
                    f.send(20, BOTH, ENTRY_M, 2, []);
                    f.send(20, UP, ENTRY_M, 2, [Rearmed]);
                }
                f.interrupt(how);
                if !after_full_release {
                    f.send(20, BOTH, ENTRY_M, 2, []);
                    f.send(20, UP, ENTRY_M, 2, [Rearmed]);
                }
                f.neutral();
                f.normal(3);
                assert_eq!(f.suite.mask(), if after_full_release { 7 } else { 3 });
            }
        }
    }

    #[test]
    fn a_new_valid_release_after_cancel_survives_loss_before_the_next_neutral() {
        let mut f = Feed::default();
        f.neutral();
        f.exit(1, FAR, ENTRY_M);
        f.send(20, TRIGGER, ENTRY_M, 2, []);
        f.admit(2);
        f.send(20, GRIP, ENTRY_M, 2, [Released]);
        f.interrupt(0);
        f.send(20, UP, ENTRY_M, 2, [Rearmed]);
        assert_eq!(f.suite.mask(), 0b001100);
    }

    #[test]
    fn held_entry_needs_a_known_outside_edge_unbroken_crossing_and_full_release() {
        let mut f = Feed::default();
        f.send(20, BOTH, FAR, 0, []);
        f.send(20, BOTH, ENTRY_M, 0, []);
        f.neutral();
        f.send(20, BOTH, ENTRY_M, 0, []);
        f.send(20, BOTH, ENTRY_M, 0, []);
        f.neutral();
        f.send(20, BOTH, FAR, 0, []);
        f.send(20, GRIP, ENTRY_M, 0, []);
        f.send(20, BOTH, ENTRY_M, 0, []);
        f.neutral();
        f.send(20, BOTH, FAR, 0, []);
        f.send(20, BOTH, ENTRY_M, 1, [Candidate]);
        f.send(20, BOTH, ENTRY_M, 0, []);
        f.neutral();
        f.send(20, BOTH, FAR, 0, []);
        f.send(20, BOTH, ENTRY_M, 0, []);
        f.send(20, GRIP, ENTRY_M, 0, []);
        assert_eq!(f.suite.mask(), 0);
        f.neutral();
        assert_eq!(f.suite.mask(), 0b010000);
    }

    #[test]
    fn mismatched_turn_missing_order_or_missing_rearm_cannot_prove_release() {
        let mut f = Feed::default();
        f.neutral();
        f.dwell(GRIP, 1, []);
        f.admit(1);
        f.dwell(GRIP, 1, [Released]);
        f.send(20, UP, ENTRY_M, 1, [Rearmed]);
        for (release_to, release_id, rearm_id) in [(UP, 2, 2), (GRIP, 3, 2), (GRIP, 2, 3)] {
            f.dwell(TRIGGER, 2, []);
            f.admit(2);
            f.dwell(release_to, release_id, [Released]);
            f.send(20, UP, ENTRY_M, rearm_id, [Rearmed]);
        }
        f.dwell(TRIGGER, 4, []);
        f.admit(4);
        f.dwell(GRIP, 4, [Released]);
        f.neutral();
        assert_eq!(f.suite.mask(), 0);
    }
    #[test]
    fn ordered_release_needs_sustained_single_buttons_but_recovery_does_not() {
        for (trigger_ms, grip_ms, ordered) in [
            (0, 100, false), (100, 0, false), (60, 100, false), (100, 60, false), (80, 80, true),
        ] {
            let mut f = Feed::default();
            f.neutral();
            f.exit(1, FAR, ENTRY_M);
            f.send(20, TRIGGER, ENTRY_M, 2, []);
            if trigger_ms > 0 {
                f.send(trigger_ms, TRIGGER, ENTRY_M, 2, []);
            }
            f.send(90, BOTH, ENTRY_M, 2, [Candidate]);
            f.send(150, BOTH, ENTRY_M, 2, [Admitted]);
            f.send(20, GRIP, ENTRY_M, 2, [Released]);
            if grip_ms > 0 {
                f.send(grip_ms, GRIP, ENTRY_M, 2, []);
            }
            f.send(90, UP, ENTRY_M, 2, [Rearmed]);
            assert_eq!(f.suite.mask(), if ordered { 0b001101 } else { 0b001100 });
        }
    }

    #[test]
    fn hold_limit_needs_in_zone_observation_on_the_cap_sample_itself() {
        let mut f = Feed::default();
        f.neutral();
        for (turn, at_cap, expected) in [(1, FAR, 0), (2, EXIT_M, 0b100000)] {
            f.admit(turn);
            f.send(5_830, BOTH, ENTRY_M, turn, []);
            f.send(20, BOTH, at_cap, turn, [Cancelled(Reason::Limit)]);
            f.send(20, UP, ENTRY_M, turn, [Rearmed]);
            assert_eq!(f.suite.mask(), expected);
        }
    }

    #[test]
    fn cancellation_needs_physical_distance_and_no_restart_before_neutral() {
        let mut f = Feed::default();
        f.neutral();
        f.exit(1, EXIT_M, ENTRY_M);
        f.exit(2, FAR, ENTRY_M + 0.01);
        f.admit(3);
        f.send(20, BOTH, FAR, 3, [Cancelled(Reason::Outside)]);
        f.send(20, BOTH, ENTRY_M, 4, [Candidate]);
        f.send(20, BOTH, ENTRY_M, 3, []);
        f.send(20, UP, ENTRY_M, 3, [Rearmed]);
        f.admit(5);
        f.send(6000, BOTH, ENTRY_M, 5, []);
        f.send(20, UP, ENTRY_M, 5, [Cancelled(Reason::Limit), Rearmed]);
        f.admit(6);
        f.send(20, BOTH, ENTRY_M, 6, [Cancelled(Reason::Limit)]);
        f.send(20, UP, ENTRY_M, 6, [Rearmed]);
        assert_eq!(f.suite.mask(), 0);
        f.exit(7, FAR, ENTRY_M);
        f.normal(7);
        assert_eq!(f.suite.mask(), 0b000101);
        f.normal(8);
        assert_eq!(f.suite.mask(), 0b001101);
    }
}
