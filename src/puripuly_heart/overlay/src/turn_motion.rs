use crate::basic_scroll::Geometry;
use crate::{CaptionBlock, CaptionChannel, ScrollSource};
use std::{sync::Arc, time::Duration};
use tokio::time::Instant;

const VISIBLE_ENTRY_MS: f64 = 105.;
const EXPIRY_MS: f64 = 140.;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub shifts: [f64; 2],
    pub alpha: [f32; 2],
    pub velocity: [f64; 2],
    sampled: f64,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            shifts: [0.; 2],
            alpha: [1.; 2],
            velocity: [0.; 2],
            sampled: 0.,
        }
    }
}

struct Turn<'a> {
    key: &'a str,
    generation: u64,
    channel: Option<CaptionChannel>,
    slot: usize,
    readings: bool,
    ink: Option<(i32, i32)>,
}

#[derive(Clone, Debug, PartialEq)]
struct Anchor {
    key: Arc<str>,
    generation: u64,
    channel: Option<CaptionChannel>,
    slot: usize,
    y: i32,
    ink: Option<(i32, i32)>,
}

impl Anchor {
    fn matches(&self, t: &Turn<'_>) -> bool {
        self.generation == t.generation && self.channel == t.channel && &*self.key == t.key
    }

    fn entry_visible(&self, shift: f64, g: Geometry) -> bool {
        self.ink.is_some_and(|(top, bottom)| {
            (f64::from(bottom) + shift).min(f64::from(g.height)) > (f64::from(top) + shift).max(0.)
        })
    }
}

fn reached(now: f64, end: f64) -> bool {
    (end - now) * 1_000_000. <= 0.5
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Glide {
    from: f64,
    speed: f64,
    brake: f64,
    ms: f64,
    start: Option<f64>,
}

impl Glide {
    fn new(from: f64, ms: f64) -> Self {
        Self {
            from,
            ms,
            ..Self::default()
        }
    }

    fn smooth(from: f64, speed: f64, pitch: f64, full: bool) -> Self {
        if from == 0. {
            return Self::default();
        }
        let brake = if from * speed > 0. {
            (0.2 * pitch / speed.abs()).min(40.)
        } else {
            0.
        };
        let remaining = from + 0.5 * speed * brake;
        if brake > 0. && remaining.abs() < 0.5 {
            return Self {
                from,
                speed,
                brake,
                ms: brake,
                ..Self::default()
            };
        }
        let base: f64 = if full { 130. } else { 100. };
        let travel_ms = (remaining.abs() / pitch * 130.).clamp(base, 210.);
        let speed = if brake == 0. {
            speed.signum() * speed.abs().min(3. * from.abs() / travel_ms)
        } else {
            speed
        };
        Self {
            from,
            speed,
            brake,
            ms: travel_ms + brake,
            start: None,
        }
    }

    fn sample(self, now: f64) -> (f64, f64) {
        let Some(start) = self.start else {
            return (self.from, self.speed);
        };
        if reached(now, start + self.ms) {
            return (0., 0.);
        }
        let t = (now - start).max(0.);
        if t < self.brake {
            let x = t / self.brake;
            return (
                self.from + self.speed * t * (1. - x * 0.5),
                self.speed * (1. - x),
            );
        }
        let d = self.from + self.speed * self.brake * 0.5;
        let v = if self.brake > 0. { 0. } else { self.speed };
        let duration = self.ms - self.brake;
        let x = (t - self.brake) / duration;
        let r = 1. - x;
        (
            r * r * (d * (1. + 2. * x) + v * duration * x),
            r * (v * (1. - 3. * x) - 6. * d * x / duration),
        )
    }

    fn deadline(self) -> Option<f64> {
        self.start.map(|t| t + self.ms)
    }

    fn accept(&mut self, sampled: f64, now: f64) {
        if self.deadline().is_some_and(|end| reached(sampled, end)) {
            *self = Self::default();
        } else if self.from != 0. {
            self.start.get_or_insert(now);
        }
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Track {
    motion: Glide,
    fade: Glide,
}

#[derive(Clone, Debug, PartialEq)]
struct Tracks {
    g: Geometry,
    anchors: [Option<Anchor>; 2],
    tracks: [Track; 2],
    last: Pose,
    published: f64,
    expires: [Option<f64>; 2],
    count: usize,
}

impl Tracks {
    fn new(g: Geometry) -> Self {
        Self {
            g,
            anchors: Default::default(),
            tracks: [Track::default(); 2],
            last: Pose::default(),
            published: 0.,
            expires: [None; 2],
            count: 0,
        }
    }

    fn retarget(&self, i: usize, next: &Anchor) -> Track {
        let old = self.anchors[i].as_ref().unwrap();
        let track = self.tracks[i];
        if old.slot == next.slot || old.y == next.y {
            return track;
        }
        let delta = f64::from(old.y - next.y);
        let mut distance = self.last.shifts[i] + delta;
        let pitch = f64::from(self.g.pitch);
        if let Some((top, bottom)) = next.ink {
            let edge = distance.clamp(
                (-f64::from(bottom)).min(0.),
                (f64::from(self.g.height) - f64::from(top)).max(0.),
            );
            let hidden = distance - edge;
            let lead = (2. * hidden.abs()).min(0.5 * pitch).min(edge.abs());
            distance = edge - hidden.signum() * lead;
        }
        let full = delta.abs() > 0.75 * pitch;
        let mut motion = Glide::smooth(distance, self.last.velocity[i], pitch, full);
        if motion.from != 0. && track.motion.start.is_some() {
            motion.start = Some(self.published);
        }
        Track { motion, ..track }
    }

    fn change(&mut self, turns: [Option<Turn<'_>>; 2], exception: bool) {
        let count = turns.iter().flatten().count();
        let prior: [Option<usize>; 2] = std::array::from_fn(|i| {
            let t = turns[i].as_ref()?;
            self.anchors.iter().position(|a| a.as_ref().is_some_and(|a| a.matches(t)))
        });
        let next: [Option<Anchor>; 2] = std::array::from_fn(|i| {
            let t = turns[i].as_ref()?;
            let y = self.g.effective_anchor(t.slot, t.readings);
            let key = prior[i].map_or_else(
                || Arc::from(t.key),
                |j| self.anchors[j].as_ref().unwrap().key.clone(),
            );
            Some(Anchor {
                key,
                generation: t.generation,
                channel: t.channel,
                slot: t.slot,
                y,
                ink: t.ink,
            })
        });
        let mut tracks = [Track::default(); 2];
        if !exception && self.count > 0 && count > 0 {
            if prior == [Some(0), Some(1)] {
                tracks = self.tracks;
            } else if let Some(i) = prior.iter().position(Option::is_some) {
                let survivor = self.retarget(prior[i].unwrap(), next[i].as_ref().unwrap());
                tracks[..count].fill(survivor);
            }
            for (i, t) in tracks.iter_mut().take(count).enumerate() {
                if prior[i].is_none() {
                    t.fade = Glide::new(0.8, VISIBLE_ENTRY_MS);
                }
            }
        }
        self.count = count;
        self.anchors = next;
        if self.inseparable() {
            for track in &mut tracks {
                track.fade = Glide::default();
            }
        }
        self.tracks = tracks;
        self.expires = [None; 2];
    }

    fn inseparable(&self) -> bool {
        matches!(
            self.anchors.each_ref().map(|a| a.as_ref().and_then(|a| a.ink)),
            [Some((_, end)), Some((start, _))] if end >= start
        )
    }

    fn next_tick(&self, now: f64, period: f64) -> Option<f64> {
        let mut origin = f64::INFINITY;
        let mut finish = None::<f64>;
        let mut expiry = f64::INFINITY;
        for (track, end) in self.tracks.iter().zip(self.expires) {
            if end.is_some_and(|t| self.last.sampled >= t) {
                continue;
            }
            for glide in [track.motion, track.fade] {
                if let Some(start) = glide.start {
                    origin = origin.min(start);
                    let stop = start + glide.ms;
                    finish = Some(finish.map_or(stop, |t| t.max(stop)));
                }
            }
            if let Some(stop) = end {
                let start = stop - EXPIRY_MS;
                if start <= now {
                    origin = origin.min(start);
                    expiry = expiry.min(stop);
                } else {
                    expiry = expiry.min((start + period).min(stop));
                }
            }
        }
        if !origin.is_finite() {
            return expiry.is_finite().then_some(expiry);
        }
        let spacing = finish.map_or(period, |end| {
            let span = end - origin;
            let intervals = (span / period).round().max(1.);
            period.max(span / intervals)
        });
        let next = ((now - origin) / spacing).round() + 1.;
        let tick = origin + next * spacing;
        let deadline = finish.map_or(expiry, |end| end.min(expiry));
        Some(tick.min(deadline))
    }

    fn sample(&self, now: f64) -> Pose {
        let mut pose = Pose {
            sampled: now,
            ..Pose::default()
        };
        for (i, track) in self.tracks.iter().enumerate() {
            if self.anchors[i].is_none() {
                continue;
            }
            (pose.shifts[i], pose.velocity[i]) = track.motion.sample(now);
            let mut alpha = 1. - track.fade.sample(now).0;
            if let Some(end) = self.expires[i] {
                let x = ((end - now) / EXPIRY_MS).clamp(0., 1.);
                alpha *= x * x * (3. - 2. * x);
            }
            pose.alpha[i] = alpha as f32;
        }
        pose
    }

    fn accept(&mut self, pose: Pose, now: f64) {
        for (i, track) in self.tracks.iter_mut().enumerate() {
            track.motion.accept(pose.sampled, now);
            if self.expires[i].is_some_and(|t| pose.sampled >= t) {
                track.fade = Glide::default();
                continue;
            }
            if track.fade.from != 0.
                && track.fade.start.is_none()
                && track.motion.start.is_some()
                && !self.anchors[i].as_ref()
                    .is_some_and(|a| a.entry_visible(pose.shifts[i], self.g))
            {
                continue;
            }
            track.fade.accept(pose.sampled, now);
        }
        if self.expires[..self.count]
            .iter()
            .all(|end| end.is_some_and(|t| pose.sampled >= t))
        {
            self.tracks = [Track::default(); 2];
        }
        self.last = pose;
        self.published = now;
    }

    fn deadline(&self) -> Option<f64> {
        self.tracks
            .iter()
            .flat_map(|t| [t.motion.deadline(), t.fade.deadline()])
            .flatten()
            .reduce(f64::max)
    }
}


#[derive(Clone, Debug, PartialEq)]
pub struct SmoothScene {
    epoch: Instant,
    motion: Option<Tracks>,
    exception: bool,
    group_expiry: Option<Instant>,
    refresh: [bool; 2],
}

impl Default for SmoothScene {
    fn default() -> Self {
        Self {
            epoch: Instant::now(),
            motion: None,
            exception: false,
            group_expiry: None,
            refresh: [false; 2],
        }
    }
}

impl SmoothScene {
    fn millis(&self, time: Instant) -> f64 {
        if time >= self.epoch {
            (time - self.epoch).as_nanos() as f64 / 1_000_000.
        } else {
            -((self.epoch - time).as_nanos() as f64 / 1_000_000.)
        }
    }

    fn instant(&self, ms: f64) -> Instant {
        let delta = Duration::from_secs_f64(ms.abs() / 1000.);
        if ms < 0. { self.epoch - delta } else { self.epoch + delta }
    }

    pub fn cancel_motion(&mut self) {
        self.motion = None;
        self.exception = false;
        self.group_expiry = None;
        self.refresh = [false; 2];
    }

    pub fn retire_missing(
        &mut self,
        mut retained: impl FnMut(Option<CaptionChannel>, &str, u64) -> bool,
    ) {
        let Some(motion) = &mut self.motion else { return };
        for (i, anchor) in motion.anchors.iter_mut().enumerate() {
            if anchor.as_ref().is_some_and(|a| !retained(a.channel, &a.key, a.generation)) {
                *anchor = None;
                motion.tracks[i] = Track::default();
                motion.expires[i] = None;
                self.refresh[i] = false;
            }
        }
    }

    pub fn change(
        &mut self,
        blocks: &[CaptionBlock],
        g: Geometry,
        source: &ScrollSource,
        animate: bool,
    ) {
        self.change_turns(
            blocks,
            g,
            [source.turn_ink(0), source.turn_ink(1)],
            source.canonical_exception(),
            animate,
        );
    }

    fn change_turns(
        &mut self,
        blocks: &[CaptionBlock],
        g: Geometry,
        ink: [Option<(i32, i32)>; 2],
        exception: bool,
        animate: bool,
    ) {
        if blocks.is_empty() {
            self.cancel_motion();
            return;
        }
        let motion = self.motion.get_or_insert_with(|| Tracks::new(g));
        let reset = !animate || exception || motion.g != g;
        motion.g = g;
        let turns = std::array::from_fn(|i| {
            let b = blocks.get(i)?;
            Some(Turn {
                key: &b.occupant_key,
                generation: b.occupant_generation,
                channel: b.channel,
                slot: b.slot_index,
                readings: b.reading_eligible(),
                ink: ink[i],
            })
        });
        motion.change(turns, reset);
        self.exception = exception;
        self.group_expiry = None;
        self.refresh = [false; 2];
    }

    pub fn set_expirations(&mut self, deadlines: [Option<Instant>; 2]) {
        if self.exception || self.motion.as_ref().is_some_and(Tracks::inseparable) {
            self.group_expiry = deadlines.into_iter().flatten().min();
            return;
        }
        let deadlines = deadlines.map(|t| t.map(|t| self.millis(t)));
        let Some(motion) = &mut self.motion else { return };
        for (i, end) in deadlines.into_iter().enumerate() {
            if motion.anchors[i].is_none() || motion.expires[i] == end {
                continue;
            }
            let fading = |t| motion.last.sampled > t - EXPIRY_MS;
            self.refresh[i] |= motion.expires[i].is_some_and(fading) || end.is_some_and(fading);
            motion.expires[i] = end;
        }
    }

    pub fn sample(&self, now: Instant) -> Pose {
        self.motion.as_ref().map_or_else(Pose::default, |m| m.sample(self.millis(now)))
    }

    pub fn accept(&mut self, pose: Pose, now: Instant) {
        let published = self.millis(now);
        if let Some(motion) = &mut self.motion {
            motion.accept(pose, published);
        }
        self.refresh = [false; 2];
    }

    pub fn next_due(&self, period: Duration) -> Option<Instant> {
        let motion = self.motion.as_ref()?;
        if self.refresh.contains(&true) {
            return Some(self.instant(motion.published));
        }
        let tick = motion.next_tick(motion.published, period.as_secs_f64() * 1000.);
        tick.map(|t| self.instant(t)).into_iter().chain(self.group_expiry).min()
    }

    pub fn deadline(&self) -> Option<Instant> {
        Some(self.instant(self.motion.as_ref()?.deadline()?))
    }

    pub(crate) fn last_publication(&self) -> Option<Instant> {
        self.motion.as_ref().map(|motion| self.instant(motion.published))
    }

    pub fn at_rest(&self) -> bool {
        self.motion.as_ref().is_none_or(|m| {
            m.last.shifts == [0.; 2] && m.last.alpha == [1.; 2]
                && m.tracks.iter().all(|t| t.motion.from == 0. && t.fade.from == 0.)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct Row {
        key: &'static str,
        peer: bool,
        lower: bool,
        guides: bool,
    }

    const A: Row = Row {
        key: "a",
        peer: false,
        lower: false,
        guides: false,
    };
    const B: Row = Row { key: "b", ..A };
    const C: Row = Row { key: "c", ..A };

    impl Row {
        fn lower(self) -> Self {
            Self {
                lower: true,
                ..self
            }
        }
    }

    fn change(tracks: &mut Tracks, rows: &[Row], ink: [Option<(i32, i32)>; 2], exception: bool) {
        let turns = std::array::from_fn(|i| {
            let row = rows.get(i)?;
            Some(Turn {
                key: row.key,
                generation: 0,
                channel: Some(if row.peer {
                    CaptionChannel::PeerChannel
                } else {
                    CaptionChannel::SelfChannel
                }),
                slot: if row.lower { 1 } else { i },
                readings: row.guides,
                ink: ink[i],
            })
        });
        tracks.change(turns, exception);
    }

    fn show(tracks: &mut Tracks, rows: &[Row], now: f64) -> Pose {
        let g = tracks.g;
        let ink = std::array::from_fn(|i| {
            let row = rows.get(i)?;
            let y = g.effective_anchor(if row.lower { 1 } else { i }, row.guides);
            Some((y + g.pitch / 4, y + 3 * g.pitch / 4))
        });
        change(tracks, rows, ink, false);
        let pose = tracks.sample(now);
        tracks.accept(pose, now);
        pose
    }

    #[test]
    fn interrupted_push_continues_without_exceeding_the_single_push_peak() {
        for scale in [1., 1.2] {
            let g = Geometry::new(scale);
            let pitch = f64::from(g.pitch);
            let mut t = Tracks::new(g);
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
                let p = t.sample(f64::from(ms));
                assert!((0.0..=last).contains(&p.shifts[0]));
                assert!(p.velocity[0].abs() <= peak + 1e-9);
                last = p.shifts[0];
            }
            assert!(t.sample(230.).shifts[0] > 0.);
            assert_eq!(last, 0.);
        }
    }

    #[test]
    fn promotion_preserves_motion_across_the_viewport_edge() {
        for scale in [1., 1.2] {
            let g = Geometry::new(scale);
            let pitch = f64::from(g.pitch);
            let first = g.top + g.pitch / 8;
            let height = g.pitch * 4 / 5;
            let lower = first + g.pitch;
            let ink = [Some((first, first + height)), Some((lower, lower + height))];
            let edge = f64::from(g.height);
            let mut previous: Option<(f64, f64)> = None;
            let mut hidden = false;
            let mut partially_visible = false;
            for tick in 0..=1300 {
                let mut t = Tracks::new(g);
                change(&mut t, &[A, B], ink, false);
                t.accept(t.sample(0.), 0.);
                change(&mut t, &[B, C], ink, false);
                t.accept(t.sample(10.), 10.);
                let now = 10. + f64::from(tick) / 10.;
                let last = t.sample(now);
                t.accept(last, now);
                change(&mut t, &[C, A], ink, false);
                let start = t.sample(now);
                let old_top = f64::from(lower) + last.shifts[1];
                let carried = f64::from(first) + start.shifts[0];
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
    fn burst_never_accumulates_hidden_pitches_or_resurrects_cleared_text() {
        for scale in [1., 1.2] {
            let g = Geometry::new(scale);
            for interval in [10., 16., 20., 30.] {
                let mut t = Tracks::new(g);
                show(&mut t, &[A, B], 0.);
                for (n, pair) in [[B, C], [C, A], [A, B], [B, C]].iter().enumerate() {
                    let pose = show(&mut t, pair, (n + 1) as f64 * interval);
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
    fn expiry_never_schedules_reflow_and_lower_survivors_push_one_slot() {
        let g = Geometry::new(1.);
        for peer in [false, true] {
            for guides in [false, true] {
                let b = Row { peer, guides, ..B };
                let mut t = Tracks::new(g);
                assert_eq!(show(&mut t, &[A], 0.).shifts, [0.; 2]);
                let join = show(&mut t, &[A, b], 10.);
                assert_eq!(join.shifts, [0.; 2]);
                assert_eq!(join.alpha[0], 1.);
                assert!(join.alpha[1] < 1.);
                t.accept(t.sample(150.), 150.);
                assert_eq!(show(&mut t, &[b.lower()], 160.).shifts, [0.; 2]);
                assert_eq!(t.next_tick(160., 11.), None);
                let push = show(&mut t, &[b, C], 180.);
                let slot = g.effective_anchor(1, guides) - g.effective_anchor(0, guides);
                assert_eq!(push.shifts, [f64::from(slot); 2]);
                t.accept(t.sample(410.), 410.);
                assert_eq!(show(&mut t, &[b], 420.).shifts, [0.; 2]);
                assert_eq!(t.next_tick(420., 11.), None);
            }
        }
    }

    #[test]
    fn either_survivor_finishes_the_original_push_after_partner_expiry() {
        for (index, survivor) in [(0, B), (1, C.lower())] {
            let mut t = Tracks::new(Geometry::new(1.));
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

    #[test]
    fn entry_waits_for_ink_and_expiry_never_borrows_time_after_removal() {
        let mut t = Tracks::new(Geometry::new(1.));
        show(&mut t, &[A, B], 0.);
        let start = show(&mut t, &[B, C], 10.);
        t.accept(t.sample(20.), 20.);
        let visible = t.sample(80.);
        assert_eq!(visible.alpha, start.alpha);
        t.accept(visible, 80.);
        let entering = t.sample(130.);
        assert!(entering.alpha[1] > start.alpha[1] && entering.alpha[1] < 1.);
        let visible = t.sample(185.);
        t.accept(visible, 185.);
        assert_eq!(visible.alpha, [1.; 2]);
        t.expires = [Some(8000.), None];
        assert!(t.next_tick(185., 11.).unwrap() > 7860.);
        assert_eq!(t.sample(7930.).alpha, [0.5, 1.]);
        assert_eq!(t.sample(8000.).alpha, [0., 1.]);
        show(&mut t, &[], 8000.);
        assert_eq!(t.next_tick(8000., 11.), None);
        assert_eq!(show(&mut t, &[C], 8010.).alpha, [1.; 2]);
    }

    #[test]
    fn promotion_carries_velocity_and_does_not_replay_entry() {
        let g = Geometry::new(1.);
        let mut t = Tracks::new(g);
        show(&mut t, &[C, A], 0.);
        show(&mut t, &[A, B], 10.);
        t.accept(t.sample(70.), 70.);
        let prev = t.sample(89.999);
        let last = t.sample(90.);
        t.accept(last, 91.);
        let next = show(&mut t, &[B, C], 91.);
        assert_eq!(next.shifts[0], last.shifts[1] + f64::from(g.pitch));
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
        let mut t = Tracks::new(Geometry::new(1.));
        show(&mut t, &[A, B], 0.);
        show(&mut t, &[B, C], 10.);
        t.accept(t.sample(100.), 100.);
        let start = show(&mut t, &[A, B], 101.).shifts[1];
        assert!(t.sample(106.).shifts[1] < start && start < 0.);
        let end = t.deadline().unwrap();
        assert!(t.sample(end - 1.).shifts[1] > start);
        assert!((101..end.ceil() as i32).all(|ms| t.sample(f64::from(ms)).shifts[1] < 0.));
        assert_eq!(t.sample(end).shifts[1], 0.);
    }

    #[test]
    fn overtall_ink_settles_motion_without_losing_the_next_push() {
        let g = Geometry::new(1.2);
        let mut t = Tracks::new(g);
        show(&mut t, &[C, A], 60.);
        show(&mut t, &[A, B], 70.);
        change(&mut t, &[B, C], [None; 2], true);
        let settled = t.sample(80.);
        assert_eq!(settled.shifts, [0.; 2]);
        assert_eq!(settled.alpha, [1.; 2]);
        t.accept(settled, 80.);
        assert_eq!(t.deadline(), None);
        assert_eq!(show(&mut t, &[C, A], 90.).shifts[0], f64::from(g.pitch));
    }

    #[test]
    fn updating_the_same_turns_mid_push_keeps_both_clocks() {
        let rows = [B, C].map(|row| Row {
            guides: true,
            ..row
        });
        let mut t = Tracks::new(Geometry::new(1.));
        show(&mut t, &[A, rows[0]], 0.);
        let start = show(&mut t, &rows, 10.);
        assert!(start.shifts[0] > 0.);
        t.accept(t.sample(80.), 80.);
        let end = t.deadline();
        for now in [95., 110.] {
            let expected = t.sample(now);
            let actual = show(&mut t, &rows, now);
            assert!(actual.shifts[0] > 0.);
            assert!(actual.alpha[1] > start.alpha[1] && actual.alpha[1] < 1.);
            assert_eq!(actual.shifts, expected.shifts);
            assert_eq!(actual.alpha, expected.alpha);
            assert_eq!(t.deadline(), end);
        }
    }

    #[test]
    fn both_rows_move_together_and_join_opacity_when_ink_touches() {
        let g = Geometry::new(1.);
        for (next, survivor) in [([B, C], 0), ([C, A], 1)] {
            let mut t = Tracks::new(g);
            show(&mut t, &[A, B], 0.);
            change(&mut t, &next, [Some((40, 340)), Some((360, 680))], false);
            let pose = t.sample(1.);
            assert_eq!(pose.shifts[survivor].abs(), f64::from(g.pitch));
            assert_eq!(pose.shifts[0], pose.shifts[1]);
            assert_eq!(pose.alpha[survivor], 1.);
            assert!(pose.alpha[1 - survivor] < 1.);
            t.accept(pose, 1.);
            change(&mut t, &next, [Some((40, 360)), Some((360, 680))], false);
            let merged = t.sample(30.);
            assert_eq!(merged.shifts[0], merged.shifts[1]);
            assert_eq!(merged.alpha, [1.; 2]);
        }
    }

    #[test]
    fn channel_change_is_an_arrival_and_whole_replacement_fades_together() {
        let mut t = Tracks::new(Geometry::new(1.));
        show(&mut t, &[A, B], 0.);
        let new = show(&mut t, &[Row { peer: true, ..B }, C], 5.);
        assert_eq!(new.shifts, [0.; 2]);
        assert_eq!(new.alpha[0], new.alpha[1]);
        assert!(new.alpha[0] > 0. && new.alpha[0] < 1.);
        let settled = t.sample(t.deadline().unwrap());
        assert_eq!(settled.alpha, [1.; 2]);
        assert_eq!(settled.shifts, [0.; 2]);
    }
}

