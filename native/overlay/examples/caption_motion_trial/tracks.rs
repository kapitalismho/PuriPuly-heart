use super::model::Turn;
pub use puripuly_heart_overlay::turn_motion::{Pose, Variant};
use puripuly_heart_overlay::{
    basic_scroll::Geometry,
    turn_motion::{Tracks as Motion, Turn as MotionTurn},
    CaptionChannel,
};

pub struct Tracks {
    g: Geometry,
    motion: Motion,
    registration: Option<Registration>,
}

impl Tracks {
    pub fn new(variant: Variant, g: Geometry) -> Self {
        Self {
            g,
            motion: Motion::new(variant, g),
            registration: None,
        }
    }

    pub fn change(&mut self, turns: &[Turn], ink: [Option<(i32, i32)>; 2], exception: bool) {
        let input = std::array::from_fn(|i| {
            let t = turns.get(i)?;
            Some(MotionTurn {
                key: t.id,
                generation: 0,
                slot: t.slot(i),
                channel: Some(if t.peer {
                    CaptionChannel::PeerChannel
                } else {
                    CaptionChannel::SelfChannel
                }),
                readings: t.readings.is_some(),
                ink: ink[i],
            })
        });
        self.motion.change(input, exception);
    }

    pub fn register(&mut self, step: &str) -> Result<(), &'static str> {
        if self.registration.as_ref().is_some_and(|grid| grid.next.is_some()) {
            return Err("registration sequence missed a pose");
        }
        self.registration = Registration::new(step);
        Ok(())
    }

    pub fn set_expirations(&mut self, deadlines: [Option<f64>; 2]) {
        self.motion.set_expirations(deadlines);
    }

    pub fn expiring(&self, at: f64) -> bool {
        self.motion.expiring(at)
    }

    pub fn next_tick(&self, now: f64, period: f64) -> Option<f64> {
        if let Some(grid) = &self.registration {
            return grid.next;
        }
        self.motion.next_tick(now, period)
    }

    pub fn sample(&self, now: f64) -> Pose {
        if let Some(grid) = &self.registration {
            return grid.pose(f64::from(self.g.pitch));
        }
        self.motion.sample(now)
    }

    pub fn accept(&mut self, pose: Pose, now: f64) {
        if let Some(grid) = &mut self.registration {
            grid.accept(now);
        } else {
            self.motion.accept(pose, now);
        }
    }

    pub fn deadline(&self) -> Option<f64> {
        if let Some(grid) = &self.registration {
            return grid.next;
        }
        self.motion.deadline()
    }
}

struct Registration {
    pattern: Pattern,
    index: usize,
    next: Option<f64>,
}

enum Pattern {
    Fade,
    Phase,
    Travel,
}

impl Registration {
    fn new(step: &str) -> Option<Self> {
        let pattern = match step {
            "fade" => Pattern::Fade,
            "phase" => Pattern::Phase,
            "plain" | "guides" | "rule" => Pattern::Travel,
            _ => return None,
        };
        Some(Self {
            pattern,
            index: 0,
            next: None,
        })
    }

    fn pose(&self, pitch: f64) -> Pose {
        let mut pose = Pose::default();
        match self.pattern {
            Pattern::Phase => pose.shifts = [4. - self.index as f64 * 0.25; 2],
            Pattern::Fade => pose.alpha[1] = [0.2, 0.4, 0.6, 0.8, 0.95, 1.][self.index],
            Pattern::Travel => pose.shifts = [[pitch, 187.5, 64., 21., 3.25, 0.][self.index]; 2],
        }
        pose
    }

    fn accept(&mut self, at: f64) {
        self.index += 1;
        let count = match self.pattern {
            Pattern::Phase => 17,
            Pattern::Travel | Pattern::Fade => 6,
        };
        self.next = (self.index < count).then_some(at + 100.);
    }
}

#[cfg(test)]
mod tests {
    use super::super::reading_cases::{korean, school};
    use super::*;
    use puripuly_heart_overlay::basic_scroll::progress;

    const A: Turn = Turn {
        id: "a",
        main: "A",
        secondary: "",
        languages: ["en", "en"],
        peer: false,
        lower_slot: false,
        readings: None,
    };
    const B: Turn = Turn { id: "b", ..A };
    const C: Turn = Turn { id: "c", ..A };

    fn show(tracks: &mut Tracks, turns: &[Turn], now: f64) -> Pose {
        let p = tracks.g.pitch;
        let ink = std::array::from_fn(|i| {
            let t = turns.get(i)?;
            let y = tracks.g.effective_anchor(t.slot(i), t.readings.is_some());
            Some((y + p / 4, y + 3 * p / 4))
        });
        tracks.change(turns, ink, false);
        let pose = tracks.sample(now);
        tracks.accept(pose, now);
        pose
    }

    #[test]
    fn interrupted_push_continues_without_exceeding_the_single_push_peak() {
        for scale in [1., 1.2] {
            let g = Geometry::new(scale);
            let pitch = f64::from(g.pitch);
            let mut t = Tracks::new(Variant::Smooth, g);
            show(&mut t, &[A, B], 0.);
            show(&mut t, &[B, C], 10.);
            let peak = t.sample(75.).velocity[0].abs();
            let moving = t.sample(90.);
            t.accept(moving, 90.);
            let next = show(&mut t, &[C, A], 90.);
            assert_eq!(next.shifts[0], moving.shifts[1] + pitch);
            assert_eq!(next.velocity[0], moving.velocity[1]);
            let mut last = next.shifts[0];
            for ms in 91..=310 {
                let p = t.sample(ms as f64);
                assert!((0.0..=last).contains(&p.shifts[0]));
                assert!(p.velocity[0].abs() <= peak + 1e-9);
                last = p.shifts[0];
            }
            assert!(t.sample(230.).shifts[0] > 0.);
            assert_eq!(last, 0.);
        }
    }

    #[test]
    fn smooth_promotion_preserves_motion_across_the_viewport_edge() {
        for scale in [1., 1.2] {
            let g = Geometry::new(scale);
            let pitch = f64::from(g.pitch);
            let first = g.top + g.pitch / 8;
            let height = g.pitch * 4 / 5;
            let lower = first + g.pitch;
            let ink = [Some((first, first + height)), Some((lower, lower + height))];
            let mut previous: Option<(f64, f64)> = None;
            let mut hidden = false;
            let mut partially_visible = false;
            for tick in 0..=1300 {
                let mut t = Tracks::new(Variant::Smooth, g);
                t.change(&[A, B], ink, false);
                t.accept(t.sample(0.), 0.);
                t.change(&[B, C], ink, false);
                t.accept(t.sample(10.), 10.);
                let now = 10. + f64::from(tick) / 10.;
                let last = t.sample(now);
                t.accept(last, now);
                t.change(&[C, A], ink, false);
                let start = t.sample(now);
                let old_top = f64::from(lower) + last.shifts[1];
                let carried = f64::from(first) + start.shifts[0];
                let edge = f64::from(g.height);
                if old_top <= edge {
                    partially_visible |= old_top < edge && old_top + f64::from(height) * 0.5 > edge;
                    assert!((carried - old_top).abs() < 1e-6);
                } else {
                    hidden = true;
                    assert!((edge - 0.5 * pitch..edge).contains(&carried));
                }
                assert!((start.velocity[0] - last.velocity[1]).abs() < 1e-6);
                t.accept(start, now);
                let next = t.sample(now + 16.);
                assert!(next.shifts[0] < start.shifts[0]);
                assert_eq!(next.shifts[0], next.shifts[1]);
                let end = t.deadline().unwrap() - now;
                if let Some((y, ms)) = previous {
                    assert!((next.shifts[0] - y).abs() < pitch * 0.003);
                    assert!((end - ms).abs() < 1.);
                }
                previous = Some((next.shifts[0], end));
            }
            assert!(hidden && partially_visible);
        }
    }

    #[test]
    fn smooth_burst_never_accumulates_hidden_pitches_or_resurrects_cleared_text() {
        for scale in [1., 1.2] {
            let g = Geometry::new(scale);
            for interval in [10., 16., 20., 30.] {
                let mut t = Tracks::new(Variant::Smooth, g);
                show(&mut t, &[A, B], 0.);
                for (n, pair) in [[B, C], [C, A], [A, B], [B, C]].iter().enumerate() {
                    let now = (n + 1) as f64 * interval;
                    let pose = show(&mut t, pair, now);
                    let top = f64::from(g.top + g.pitch / 4) + pose.shifts[0];
                    assert!(top + 0.25 * f64::from(g.pitch) <= f64::from(g.height));
                    assert!(pose.alpha[0] > 0.);
                    assert!(pose.velocity[0] <= 0.);
                    assert_eq!(pose.shifts[0], pose.shifts[1]);
                }
                let end = interval * 4.;
                let mut previous = t.sample(end).shifts[0];
                for ms in 1..=240 {
                    let now = end + f64::from(ms);
                    let pose = t.sample(now);
                    assert!((0.0..=previous).contains(&pose.shifts[0]));
                    previous = pose.shifts[0];
                    t.accept(pose, now);
                }
                assert_eq!(previous, 0.);
                assert_eq!(t.next_tick(end + 240., 11.), None);
                show(&mut t, &[C, A], 500.);
                show(&mut t, &[], 530.);
                assert_eq!(t.next_tick(530., 11.), None);
                let fresh = show(&mut t, &[C], 550.);
                assert_eq!(fresh.shifts, [0.; 2]);
                assert_eq!(fresh.alpha, [1.; 2]);
            }
        }
    }

    #[test]
    fn expiry_never_schedules_reflow_and_lower_survivors_push_one_pitch() {
        let g = Geometry::new(1.);
        for variant in [Variant::Off, Variant::Basic, Variant::Smooth] {
            for peer in [false, true] {
                let b = Turn { peer, ..B };
                let mut t = Tracks::new(variant, g);
                assert_eq!(show(&mut t, &[A], 0.).shifts, [0.; 2]);
                let join = show(&mut t, &[A, b], 10.);
                assert_eq!(join.shifts, [0.; 2]);
                assert_eq!(join.alpha[0], 1.);
                assert_eq!(join.alpha[1] < 1., variant == Variant::Smooth);
                t.accept(t.sample(150.), 150.);
                assert_eq!(show(&mut t, &[b.lower()], 160.).shifts, [0.; 2]);
                assert_eq!(t.next_tick(160., 11.), None);
                let revised = Turn { main: "new", ..b };
                assert_eq!(show(&mut t, &[revised.lower()], 170.).shifts, [0.; 2]);
                assert_eq!(t.next_tick(170., 11.), None);
                let push = show(&mut t, &[revised, C], 180.);
                let distance = if variant == Variant::Off {
                    0.
                } else {
                    f64::from(g.pitch)
                };
                assert_eq!(push.shifts, [distance; 2]);
                t.accept(t.sample(410.), 410.);
                assert_eq!(show(&mut t, &[revised], 420.).shifts, [0.; 2]);
                assert_eq!(t.next_tick(420., 11.), None);
            }
        }
    }

    #[test]
    fn either_survivor_finishes_the_original_push_after_partner_expiry() {
        let g = Geometry::new(1.);
        for variant in [Variant::Basic, Variant::Smooth] {
            for (index, survivor) in [(0, B), (1, C.lower())] {
                let mut t = Tracks::new(variant, g);
                show(&mut t, &[A, B], 0.);
                show(&mut t, &[B, C], 10.);
                t.accept(t.sample(80.), 80.);
                let before = t.sample(90.);
                let later = t.sample(110.);
                let retained = show(&mut t, &[survivor], 90.);
                assert!(retained.shifts[0] > 0.);
                assert_eq!(retained.shifts[0], before.shifts[index]);
                assert_eq!(retained.velocity[0], before.velocity[index]);
                assert_eq!(retained.alpha[0], before.alpha[index]);
                let next = t.sample(110.);
                assert!(next.shifts[0] < retained.shifts[0]);
                assert_eq!(next.shifts[0], later.shifts[index]);
                assert_eq!(next.alpha[0], later.alpha[index]);
                let settled = t.sample(230.);
                assert_eq!(settled.shifts, [0.; 2]);
                assert_eq!(settled.alpha, [1.; 2]);
                t.accept(settled, 230.);
                assert_eq!(t.next_tick(230., 11.), None);
            }
        }
    }

    #[test]
    fn entry_waits_for_ink_and_expiry_never_borrows_time_after_removal() {
        let mut t = Tracks::new(Variant::Smooth, Geometry::new(1.));
        show(&mut t, &[A, B], 0.);
        let start = show(&mut t, &[B, C], 10.);
        t.accept(t.sample(20.), 20.);
        let visible = t.sample(80.);
        assert_eq!(visible.alpha, start.alpha);
        t.accept(visible, 80.);
        let revised = show(&mut t, &[B, Turn { main: "updated", ..C }], 130.);
        assert!(revised.alpha[1] > start.alpha[1] && revised.alpha[1] < 1.);
        let visible = t.sample(185.);
        t.accept(visible, 185.);
        assert_eq!(visible.alpha, [1.; 2]);
        t.set_expirations([Some(8000.), None]);
        assert!(t.next_tick(185., 11.).unwrap() > 7860.);
        assert_eq!(t.sample(7930.).alpha, [0.5, 1.]);
        assert_eq!(t.sample(8000.).alpha, [0., 1.]);
        show(&mut t, &[], 8000.);
        assert_eq!(t.next_tick(8000., 11.), None);
        assert_eq!(show(&mut t, &[C], 8010.).alpha, [1.; 2]);
    }

    #[test]
    fn basic_uses_submitted_position_and_publication_clock() {
        let g = Geometry::new(1.);
        let mut t = Tracks::new(Variant::Basic, g);
        show(&mut t, &[A, B], 0.);
        t.change(&[B, C], [None; 2], false);
        let launch = t.sample(17.);
        assert_eq!(launch.shifts, [g.pitch as f64; 2]);
        t.accept(launch, 30.);
        assert_eq!(t.deadline(), Some(30. + 220.));
        let halfway = t.sample(30. + 110.);
        assert_eq!(halfway.shifts, [g.pitch as f64 * (1. - progress(110.)); 2]);
        t.accept(halfway, 150.);
        let back = show(&mut t, &[A, B], 170.);
        assert_eq!(back.shifts, [halfway.shifts[0] - f64::from(g.pitch); 2]);
        let end = 170. + 220.;
        let rest = t.sample(end);
        assert_eq!(rest.shifts, [0.; 2]);
        assert_eq!(t.deadline(), Some(end));
        t.accept(rest, end);
        assert_eq!(t.deadline(), None);
    }

    #[test]
    fn promotion_carries_velocity_and_does_not_replay_entry() {
        let g = Geometry::new(1.);
        let mut t = Tracks::new(Variant::Smooth, g);
        show(&mut t, &[C, A], 0.);
        show(&mut t, &[A, B], 10.);
        t.accept(t.sample(70.), 70.);
        let prev = t.sample(89.999);
        let last = t.sample(90.);
        t.accept(last, 91.);
        let next = show(&mut t, &[B, C], 91.);
        assert_eq!(next.shifts[0], last.shifts[1] + g.pitch as f64);
        let before = (last.shifts[1] - prev.shifts[1]) * 1000.;
        let after = (t.sample(91.001).shifts[0] - next.shifts[0]) * 1000.;
        assert!(before < 0. && (after - before).abs() < 0.001);
        assert!(next.alpha[0] > last.alpha[1] && next.alpha[0] < 1.);
        assert!(next.alpha[1] > 0. && next.alpha[1] < next.alpha[0]);
        let later = t.sample(180.);
        assert_eq!(later.alpha[0], 1.);
        assert!(later.alpha[1] < 1.);
    }

    #[test]
    fn reversal_brakes_before_returning_without_crossing_target() {
        let mut t = Tracks::new(Variant::Smooth, Geometry::new(1.));
        show(&mut t, &[A, B], 0.);
        show(&mut t, &[B, C], 10.);
        t.accept(t.sample(100.), 100.);
        let start = show(&mut t, &[A, B], 101.).shifts[1];
        assert!(t.sample(106.).shifts[1] < start && start < 0.);
        let end = t.deadline().unwrap();
        assert!(t.sample(end - 1.).shifts[1] > start);
        assert!((101..end.ceil() as i32).all(|i| t.sample(i as f64).shifts[1] < 0.));
        assert_eq!(t.sample(end).shifts[1], 0.);
    }

    #[test]
    fn canonical_exception_settles_motion_without_losing_the_next_push() {
        let g = Geometry::new(1.2);
        for variant in [Variant::Basic, Variant::Smooth] {
            let mut t = Tracks::new(variant, g);
            show(&mut t, &[C, A], 60.);
            show(&mut t, &[A, B], 70.);
            t.change(&[B, C], [None; 2], true);
            let settled = t.sample(80.);
            assert_eq!(settled.shifts, [0.; 2]);
            assert_eq!(settled.alpha, [1.; 2]);
            t.accept(settled, 80.);
            assert_eq!(t.deadline(), None);
            assert_eq!(show(&mut t, &[C, A], 90.).shifts[0], g.pitch as f64);
        }
    }

    #[test]
    fn guide_readiness_and_revision_keep_both_clocks() {
        let mut t = Tracks::new(Variant::Smooth, Geometry::new(1.));
        show(&mut t, &[A, korean(false, false)], 0.);
        let start = show(&mut t, &[korean(false, false), school(false)], 10.);
        assert!(start.shifts[0] > 0.);
        t.accept(t.sample(80.), 80.);
        let end = t.deadline();
        for (now, revised) in [(95., false), (110., true)] {
            let expected = t.sample(now);
            let actual = show(&mut t, &[korean(true, revised), school(false)], now);
            assert!(actual.shifts[0] > 0.);
            assert!(actual.alpha[1] > start.alpha[1] && actual.alpha[1] < 1.);
            assert_eq!(actual.shifts, expected.shifts);
            assert_eq!(actual.alpha, expected.alpha);
            assert_eq!(t.deadline(), end);
        }
    }

    #[test]
    fn stationary_guides_and_translation_keep_the_retained_slot() {
        for variant in [Variant::Off, Variant::Basic, Variant::Smooth] {
            let mut t = Tracks::new(variant, Geometry::new(1.));
            show(&mut t, &[A, korean(false, false)], 0.);
            for (now, ready, revised) in [(10., false, false), (20., true, false), (30., true, true)]
            {
                let pose = show(&mut t, &[korean(ready, revised).lower()], now);
                assert_eq!(pose.shifts, [0.; 2]);
                assert_eq!(pose.alpha, [1.; 2]);
                assert_eq!(t.next_tick(now, 11.), None);
            }
            let push = show(&mut t, &[korean(true, true), school(false)], 40.);
            assert_eq!(push.shifts[0] > 0., variant != Variant::Off);
        }
    }

    #[test]
    fn smooth_moves_both_rows_together_and_joins_opacity_when_ink_touches() {
        let g = Geometry::new(1.);
        for (next, survivor) in [([B, C], 0), ([C, A], 1)] {
            let mut t = Tracks::new(Variant::Smooth, g);
            show(&mut t, &[A, B], 0.);
            t.change(&next, [Some((40, 340)), Some((360, 680))], false);
            let pose = t.sample(1.);
            assert_eq!(pose.shifts[survivor].abs(), g.pitch as f64);
            assert_eq!(pose.shifts[0], pose.shifts[1]);
            assert_eq!(pose.alpha[survivor], 1.);
            assert!(pose.alpha[1 - survivor] < 1.);
            t.accept(pose, 1.);
            t.change(&next, [Some((40, 360)), Some((360, 680))], false);
            let merged = t.sample(30.);
            assert_eq!(merged.shifts[0], merged.shifts[1]);
            assert_eq!(merged.alpha, [1.; 2]);
        }
    }

    #[test]
    fn channel_change_is_an_arrival_and_whole_replacement_fades_together() {
        let mut t = Tracks::new(Variant::Smooth, Geometry::new(1.));
        show(&mut t, &[A, B], 0.);
        let new = show(&mut t, &[Turn { peer: true, ..B }, C], 5.);
        assert_eq!(new.shifts, [0.; 2]);
        assert_eq!(new.alpha[0], new.alpha[1]);
        assert!(new.alpha[0] > 0. && new.alpha[0] < 1.);
        let settled = t.sample(t.deadline().unwrap());
        assert_eq!(settled.alpha, [1.; 2]);
        assert_eq!(settled.shifts, [0.; 2]);
    }
}
