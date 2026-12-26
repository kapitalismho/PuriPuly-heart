pub const ENTRY_M: f32 = 0.18;
pub const EXIT_M: f32 = 0.28;
pub const TRACKING_GRACE_MS: u64 = 250;
const ADMISSION_MS: u64 = 150;
const LIMIT_MS: u64 = 6_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hand {
    Left,
    Right,
}

#[derive(Clone, Copy)]
pub enum Interruption {
    SamplingGap,
    TrackingExpired,
}

#[derive(Default)]
pub struct Continuity {
    last_sample: Option<u64>,
    pose_lost: Option<u64>,
}

impl Continuity {
    pub fn observing(&self) -> bool { self.last_sample.is_some() }

    pub fn retire(&mut self) -> bool { std::mem::take(self).observing() }

    pub fn interruption(&self, ms: u64) -> Option<Interruption> {
        if self.last_sample.is_some_and(|last| ms - last >= super::MAX_GAP.as_millis() as u64) {
            Some(Interruption::SamplingGap)
        } else if self.pose_lost.is_some_and(|lost| ms - lost >= TRACKING_GRACE_MS) {
            Some(Interruption::TrackingExpired)
        } else { None }
    }

    pub fn record(&mut self, ms: u64, tracked: bool) {
        self.last_sample = Some(ms);
        if tracked { self.pose_lost = None; } else { self.pose_lost.get_or_insert(ms); }
    }
}

pub type Pose = [[f32; 4]; 3];

fn rigid(pose: &Pose) -> bool {
    const EPS: f32 = 0.001;
    let [x, y, z] = pose;
    let dot = |a: &[f32; 4], b: &[f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let expected_z = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ];
    pose.iter().all(|row| row[3].is_finite())
        && (dot(x, x) - 1.0).abs() <= EPS
        && (dot(y, y) - 1.0).abs() <= EPS
        && dot(x, y).abs() <= EPS
        && expected_z.iter().zip(z).all(|(a, b)| (a - b).abs() <= EPS)
}

pub fn temple_distance_m(hand: Hand, head: Pose, controller: Pose) -> Option<f32> {
    if !rigid(&head) || !rigid(&controller) {
        return None;
    }
    let local_x = match hand {
        Hand::Left => -0.11,
        Hand::Right => 0.11,
    };
    let local_z = -0.05;
    let squared: f32 = head.iter().zip(controller).map(|(h, c)| {
        let delta = (c[3] - h[3]) - (local_x * h[0] + local_z * h[2]);
        delta * delta
    }).sum();
    squared.is_finite().then(|| squared.sqrt())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Brush,
    Outside,
    Tracking,
    Input,
    Limit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Candidate,
    Admitted,
    Released,
    Cancelled(Reason),
    Rearmed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    pub turn: u64,
    pub kind: Kind,
}

struct Hold {
    since: u64,
    tracking_lost: Option<u64>,
    admitted: bool,
}

impl Hold {
    fn observe(&mut self, ms: u64, buttons: Option<(bool, bool)>, distance_m: Option<f32>) -> Option<Kind> {
        let Some((trigger, grip)) = buttons else {
            return Some(Kind::Cancelled(Reason::Input));
        };
        let age = ms.saturating_sub(self.since);
        if age >= LIMIT_MS {
            return Some(Kind::Cancelled(Reason::Limit));
        }
        if self.tracking_lost.is_some_and(|lost| ms.saturating_sub(lost) >= TRACKING_GRACE_MS) {
            return Some(Kind::Cancelled(Reason::Tracking));
        }
        let held = trigger && grip;
        let Some(distance) = distance_m else {
            self.tracking_lost.get_or_insert(ms);
            return (!held).then_some(Kind::Cancelled(Reason::Tracking));
        };
        self.tracking_lost = None;
        if distance > EXIT_M {
            Some(Kind::Cancelled(Reason::Outside))
        } else if !held {
            Some(if self.admitted { Kind::Released } else { Kind::Cancelled(Reason::Brush) })
        } else if !self.admitted && age >= ADMISSION_MS {
            self.admitted = true;
            Some(Kind::Admitted)
        } else {
            None
        }
    }
}

#[derive(Default)]
enum State {
    #[default]
    AwaitNeutral,
    Armed,
    Holding(Hold),
}

#[derive(Default)]
pub struct Gesture {
    state: State,
    turn: u64,
}

impl Gesture {
    pub fn interrupt(&mut self, reason: Reason) -> Option<Event> {
        let previous = std::mem::take(self);
        matches!(previous.state, State::Holding(_))
            .then_some(Event { turn: previous.turn, kind: Kind::Cancelled(reason) })
    }

    pub fn observe(&mut self, ms: u64, buttons: Option<(bool, bool)>, distance_m: Option<f32>, mut emit: impl FnMut(Event)) {
        let distance_m = distance_m.filter(|d| d.is_finite() && *d >= 0.0);
        match &mut self.state {
            State::AwaitNeutral => (),
            State::Armed => match (buttons, distance_m) {
                (Some((true, true)), Some(d)) if d <= ENTRY_M => {
                    self.turn += 1;
                    self.state = State::Holding(Hold { since: ms, tracking_lost: None, admitted: false });
                    emit(Event { turn: self.turn, kind: Kind::Candidate });
                    return;
                }
                (None, _) | (_, None) | (Some((true, true)), _) => self.state = State::AwaitNeutral,
                _ => return,
            },
            State::Holding(hold) => {
                let Some(kind) = hold.observe(ms, buttons, distance_m) else { return };
                emit(Event { turn: self.turn, kind });
                if kind == Kind::Admitted {
                    return;
                }
                self.state = State::AwaitNeutral;
            }
        }
        if buttons == Some((false, false)) && distance_m.is_some() {
            self.state = State::Armed;
            emit(Event { turn: self.turn, kind: Kind::Rearmed });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Kind::*;
    use Reason::*;

    fn at(x: f32, y: f32, z: f32) -> Pose {
        [[1., 0., 0., x], [0., 1., 0., y], [0., 0., 1., z]]
    }

    #[test]
    fn temples_mirror_in_rotated_and_translated_head_space() {
        let head = [[0., 0., 1., 1.], [1., 0., 0., 1.5], [0., 1., 0., -2.]];
        for (hand, y, other_y) in [(Hand::Left, 1.38, 1.62), (Hand::Right, 1.62, 1.38)] {
            assert!(temple_distance_m(hand, head, at(0.94, y, -2.)).unwrap() < 0.04);
            assert!(temple_distance_m(hand, head, at(0.94, other_y, -2.)).unwrap() > ENTRY_M);
            assert!(temple_distance_m(hand, head, at(0.94, y, -1.7)).unwrap() > EXIT_M);
        }
    }

    #[test]
    fn malformed_head_or_controller_never_supplies_distance() {
        let valid = at(0., 0., 0.);
        for (row, col, value) in [(1, 3, f32::NAN), (0, 2, f32::INFINITY), (0, 0, 0.),
                                  (1, 0, 0.5), (2, 2, -1.), (2, 2, 2.)] {
            let mut invalid = valid;
            invalid[row][col] = value;
            assert_eq!(temple_distance_m(Hand::Left, invalid, valid), None);
            assert_eq!(temple_distance_m(Hand::Left, valid, invalid), None);
        }
    }

    type Buttons = Option<(bool, bool)>;
    const UP: Buttons = Some((false, false));
    const HELD: Buttons = Some((true, true));
    const TRIGGER: Buttons = Some((true, false));
    const GRIP: Buttons = Some((false, true));
    const NEAR: Option<f32> = Some(ENTRY_M);
    const EDGE: Option<f32> = Some(EXIT_M);
    const FAR: Option<f32> = Some(EXIT_M + 0.001);

    fn trace(samples: &[(u64, Buttons, Option<f32>)]) -> Vec<(u64, u64, Kind)> {
        let mut events = Vec::new();
        let mut g = Gesture::default();
        for &(ms, buttons, distance) in samples {
            g.observe(ms, buttons, distance, |e| events.push((ms, e.turn, e.kind)));
        }
        events
    }

    #[test]
    fn only_a_fresh_in_zone_chord_can_start() {
        assert_eq!(trace(&[
            (0, HELD, NEAR), (10, UP, FAR), (20, TRIGGER, FAR),
            (30, HELD, EDGE), (40, HELD, NEAR), (200, HELD, NEAR),
            (210, UP, NEAR), (220, GRIP, NEAR), (230, HELD, NEAR),
            (379, HELD, EDGE), (380, HELD, EDGE), (390, TRIGGER, EDGE),
            (400, HELD, NEAR), (410, GRIP, NEAR), (420, UP, FAR),
        ]), [
            (10, 0, Rearmed), (210, 0, Rearmed), (230, 1, Candidate), (380, 1, Admitted),
            (390, 1, Released), (420, 1, Rearmed),
        ]);
    }

    #[test]
    fn no_admission_inferred_from_a_release_sample() {
        for released_at in [140, 160, 161] {
            assert_eq!(trace(&[(0, UP, NEAR), (10, HELD, NEAR), (139, HELD, NEAR),
                               (released_at, UP, NEAR)]), [
                (0, 0, Rearmed), (10, 1, Candidate), (released_at, 1, Cancelled(Brush)),
                (released_at, 1, Rearmed),
            ]);
        }
    }

    #[test]
    fn leaving_exit_cancels_and_held_reentry_cannot_replay() {
        assert_eq!(trace(&[
            (0, UP, FAR), (10, HELD, NEAR), (160, HELD, EDGE), (170, HELD, FAR),
            (180, HELD, NEAR), (190, TRIGGER, NEAR), (200, HELD, NEAR), (210, UP, NEAR),
            (220, HELD, NEAR), (370, HELD, NEAR), (380, GRIP, NEAR), (390, UP, NEAR),
        ]), [
            (0, 0, Rearmed), (10, 1, Candidate), (160, 1, Admitted), (170, 1, Cancelled(Outside)),
            (210, 1, Rearmed), (220, 2, Candidate), (370, 2, Admitted), (380, 2, Released),
            (390, 2, Rearmed),
        ]);
    }

    #[test]
    fn threshold_sample_outside_is_not_admission_or_release() {
        assert_eq!(trace(&[(0, UP, NEAR), (10, HELD, NEAR), (160, HELD, FAR), (170, UP, FAR),
                           (180, HELD, NEAR), (330, HELD, NEAR), (340, UP, FAR)]), [
            (0, 0, Rearmed), (10, 1, Candidate), (160, 1, Cancelled(Outside)), (170, 1, Rearmed),
            (180, 2, Candidate), (330, 2, Admitted), (340, 2, Cancelled(Outside)), (340, 2, Rearmed),
        ]);
    }

    #[test]
    fn limit_counts_from_candidate_and_precedes_release() {
        for buttons in [HELD, GRIP] {
            assert_eq!(trace(&[(0, UP, NEAR), (10, HELD, NEAR), (160, HELD, NEAR),
                               (6009, HELD, EDGE), (6010, buttons, EDGE), (6020, HELD, NEAR),
                               (6030, UP, NEAR)]), [
                (0, 0, Rearmed), (10, 1, Candidate), (160, 1, Admitted),
                (6010, 1, Cancelled(Limit)), (6030, 1, Rearmed),
            ]);
        }
    }

    #[test]
    fn brief_pose_loss_with_held_chord_can_recover_but_cannot_admit_blind() {
        assert_eq!(trace(&[(0, UP, NEAR), (10, HELD, NEAR), (110, HELD, None),
                           (160, HELD, None), (359, HELD, EDGE), (369, UP, EDGE)]), [
            (0, 0, Rearmed), (10, 1, Candidate), (359, 1, Admitted),
            (369, 1, Released), (369, 1, Rearmed),
        ]);
    }

    #[test]
    fn expiry_checked_even_on_first_recovered_pose() {
        for recovered in [450, 477] {
            assert_eq!(trace(&[(0, UP, NEAR), (10, HELD, NEAR), (160, HELD, NEAR),
                               (200, HELD, None), (400, HELD, None), (recovered, GRIP, EDGE),
                               (500, HELD, NEAR), (510, UP, NEAR), (520, HELD, NEAR)]), [
                (0, 0, Rearmed), (10, 1, Candidate), (160, 1, Admitted),
                (recovered, 1, Cancelled(Tracking)), (510, 1, Rearmed), (520, 2, Candidate),
            ]);
        }
    }

    #[test]
    fn release_without_pose_is_never_deferred_or_replayed() {
        for invalid in [None, Some(f32::NAN), Some(-0.1)] {
            assert_eq!(trace(&[(0, UP, NEAR), (10, HELD, NEAR), (160, HELD, NEAR),
                               (180, GRIP, invalid), (190, UP, invalid), (200, HELD, NEAR),
                               (210, GRIP, NEAR), (220, UP, NEAR), (230, HELD, NEAR)]), [
                (0, 0, Rearmed), (10, 1, Candidate), (160, 1, Admitted),
                (180, 1, Cancelled(Tracking)), (220, 1, Rearmed), (230, 2, Candidate),
            ]);
        }
    }

    #[test]
    fn action_inactivity_is_not_neutral_even_with_good_tracking() {
        assert_eq!(trace(&[
            (0, UP, NEAR), (10, GRIP, NEAR), (20, None, NEAR), (30, HELD, NEAR),
            (40, UP, NEAR), (50, HELD, NEAR), (200, HELD, NEAR), (210, None, NEAR),
            (220, HELD, NEAR), (230, GRIP, NEAR), (240, HELD, NEAR), (250, UP, NEAR),
            (260, HELD, NEAR), (410, HELD, NEAR), (420, UP, NEAR),
        ]), [
            (0, 0, Rearmed), (40, 0, Rearmed), (50, 1, Candidate), (200, 1, Admitted),
            (210, 1, Cancelled(Input)), (250, 1, Rearmed), (260, 2, Candidate),
            (410, 2, Admitted), (420, 2, Released), (420, 2, Rearmed),
        ]);
    }
}
