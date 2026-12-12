use crate::basic_scroll::{progress, Geometry, DURATION_MS};
use crate::{CaptionBlock, CaptionChannel, ScrollSource};
use std::{sync::Arc, time::Duration};
use tokio::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Variant {
    Off,
    Basic,
    Smooth,
}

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

pub struct Turn<'a> {
    pub key: &'a str,
    pub generation: u64,
    pub channel: Option<CaptionChannel>,
    pub slot: usize,
    pub readings: bool,
    pub ink: Option<(i32, i32)>,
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

    fn sample(self, now: f64, basic: bool) -> (f64, f64) {
        let Some(start) = self.start else {
            return (self.from, self.speed);
        };
        if reached(now, start + self.ms) {
            return (0., 0.);
        }
        let t = (now - start).max(0.);
        if basic {
            return (self.from * (1. - progress(t)), 0.);
        }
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
pub struct Tracks {
    variant: Variant,
    g: Geometry,
    anchors: [Option<Anchor>; 2],
    tracks: [Track; 2],
    last: Pose,
    published: f64,
    expires: [Option<f64>; 2],
    count: usize,
}

impl Tracks {
    pub fn new(variant: Variant, g: Geometry) -> Self {
        Self {
            variant,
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
        if self.variant == Variant::Basic {
            return Track {
                motion: Glide::new(distance, DURATION_MS as f64),
                ..track
            };
        }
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

    pub fn change(&mut self, turns: [Option<Turn<'_>>; 2], exception: bool) {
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
        if !exception && self.variant != Variant::Off && self.count > 0 && count > 0 {
            if prior == [Some(0), Some(1)] {
                tracks = self.tracks;
            } else if let Some(i) = prior.iter().position(Option::is_some) {
                let survivor = self.retarget(prior[i].unwrap(), next[i].as_ref().unwrap());
                tracks[..count].fill(survivor);
            }
            if self.variant == Variant::Smooth {
                for (i, t) in tracks.iter_mut().take(count).enumerate() {
                    if prior[i].is_none() {
                        t.fade = Glide::new(0.8, VISIBLE_ENTRY_MS);
                    }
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

    pub fn set_expirations(&mut self, deadlines: [Option<f64>; 2]) {
        if self.variant == Variant::Smooth {
            self.expires = deadlines;
        }
    }

    pub fn expiring(&self, at: f64) -> bool {
        self.expires.iter().flatten().any(|t| at > t - EXPIRY_MS)
    }

    pub fn next_tick(&self, now: f64, period: f64) -> Option<f64> {
        if self.variant != Variant::Smooth {
            return self.deadline().map(|end| (now + period).min(end));
        }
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

    pub fn sample(&self, now: f64) -> Pose {
        let mut pose = Pose {
            sampled: now,
            ..Pose::default()
        };
        if self.variant == Variant::Off {
            return pose;
        }
        if self.variant == Variant::Basic {
            pose.shifts[..self.count].fill(self.tracks[0].motion.sample(now, true).0);
            return pose;
        }
        for (i, track) in self.tracks.iter().enumerate() {
            if self.anchors[i].is_none() {
                continue;
            }
            (pose.shifts[i], pose.velocity[i]) = track.motion.sample(now, false);
            let mut alpha = 1. - track.fade.sample(now, false).0;
            if let Some(end) = self.expires[i] {
                let x = ((end - now) / EXPIRY_MS).clamp(0., 1.);
                alpha *= x * x * (3. - 2. * x);
            }
            pose.alpha[i] = alpha as f32;
        }
        pose
    }

    pub fn accept(&mut self, pose: Pose, now: f64) {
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

    pub fn deadline(&self) -> Option<f64> {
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
        let motion = self.motion.get_or_insert_with(|| Tracks::new(Variant::Smooth, g));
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

    pub fn settle_canonical(&mut self) {
        if let Some(motion) = &mut self.motion {
            motion.tracks = [Track::default(); 2];
            motion.last.shifts = [0.; 2];
            motion.last.velocity = [0.; 2];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn change(scene: &mut SmoothScene, blocks: &[CaptionBlock]) {
        let g = Geometry::new(1.);
        let mut placed = blocks.to_vec();
        g.place(&mut placed);
        let ink = std::array::from_fn(|i| {
            let y = g.anchor(placed.get(i)?.slot_index);
            Some((y + g.pitch / 4, y + 3 * g.pitch / 4))
        });
        scene.change_turns(&placed, g, ink, false, true);
    }

    #[test]
    fn coalesced_retirement_keeps_the_lower_survivor_but_not_the_returning_key() {
        let mut scene = SmoothScene::default();
        let now = Instant::now();
        let mut blocks = [CaptionBlock::new("a", "A"), CaptionBlock::new("b", "B")];
        change(&mut scene, &blocks);
        scene.accept(scene.sample(now), now);
        scene.retire_missing(|_, key, _| key == "b");
        blocks.swap(0, 1);
        blocks[0].id = "revised".into();
        change(&mut scene, &blocks);
        let pose = scene.sample(now);
        assert_eq!(pose.shifts, [f64::from(Geometry::new(1.).pitch); 2]);
        assert_eq!(pose.alpha, [1., 0.2]);
        scene.accept(pose, now);
        scene.cancel_motion();
        change(&mut scene, &blocks);
        let hydrated = scene.sample(now);
        assert_eq!(hydrated.shifts, [0.; 2]);
        assert_eq!(hydrated.alpha, [1.; 2]);
    }

    #[test]
    fn generation_and_channel_distinguish_identical_occupant_keys() {
        let mut scene = SmoothScene::default();
        let now = Instant::now();
        let mut blocks = [CaptionBlock::new("a", "A"), CaptionBlock::new("b", "B")];
        change(&mut scene, &blocks);
        scene.accept(scene.sample(now), now);
        blocks[0].occupant_generation += 1;
        blocks[1].channel = Some(CaptionChannel::PeerChannel);
        change(&mut scene, &blocks);
        assert_eq!(scene.sample(now).alpha, [0.2; 2]);
    }

    #[test]
    fn slow_submissions_skip_missed_ticks_without_moving_the_clock_or_replaying_after_clear() {
        let mut scene = SmoothScene::default();
        let start = Instant::now();
        let ms = Duration::from_millis;
        let period = ms(11);
        let a = CaptionBlock::new("a", "A");
        change(&mut scene, &[a.clone().with_slot(1, 0.)]);
        scene.accept(scene.sample(start), start);
        change(&mut scene, &[a, CaptionBlock::new("b", "B")]);
        scene.accept(scene.sample(start), start);
        assert_eq!(scene.next_due(period), Some(start + period));
        scene.accept(scene.sample(start + period), start + ms(16));
        assert_eq!(scene.next_due(period), Some(start + ms(22)));
        scene.accept(scene.sample(start + ms(22)), start + ms(42));
        assert_eq!(scene.next_due(period), Some(start + ms(55)));
        assert_eq!(scene.last_publication(), Some(start + ms(42)));
        scene.cancel_motion();
        assert_eq!(scene.next_due(period), None);
    }

    #[test]
    fn overlapping_motion_and_fade_share_the_last_frame_but_never_delay_expiry() {
        let mut scene = SmoothScene::default();
        let start = Instant::now();
        let ms = Duration::from_millis;
        let a = CaptionBlock::new("a", "A");
        change(&mut scene, &[a.clone().with_slot(1, 0.)]);
        scene.accept(scene.sample(start), start);
        let g = Geometry::new(1.);
        let mut turns = [a, CaptionBlock::new("b", "B")];
        g.place(&mut turns);
        let ink = [Some((50, 200)), Some((445, 595))];
        scene.change_turns(&turns, g, ink, false, true);
        scene.accept(scene.sample(start), start);
        let entering = start + ms(32);
        scene.accept(scene.sample(entering), entering);
        let moving = start + ms(121);
        scene.accept(scene.sample(moving), moving);
        let end = scene.deadline().unwrap();
        assert_eq!(end, entering + ms(105));
        assert_eq!(scene.next_due(ms(11)), Some(end));
        let expires = start + ms(128);
        scene.set_expirations([Some(expires), None]);
        scene.accept(scene.sample(moving), moving);
        assert_eq!(scene.next_due(ms(11)), Some(expires));
        scene.accept(scene.sample(expires), expires);
        assert_eq!(scene.next_due(ms(11)), Some(end));
        scene.accept(scene.sample(end), end);
        assert_eq!(scene.next_due(ms(11)), None);
    }

    #[test]
    fn fractional_final_interval_is_shared_without_an_extra_fade_submission() {
        let mut scene = SmoothScene::default();
        let start = Instant::now();
        let period = Duration::from_secs_f64(1. / 60.);
        let a = CaptionBlock::new("a", "A");
        change(&mut scene, std::slice::from_ref(&a));
        scene.accept(scene.sample(start), start);
        change(&mut scene, &[a, CaptionBlock::new("b", "B")]);
        scene.accept(scene.sample(start), start);
        let mut previous = start;
        let mut samples = 0;
        while let Some(due) = scene.next_due(period) {
            assert!((period..=Duration::from_millis(18)).contains(&(due - previous)));
            scene.accept(scene.sample(due), due);
            previous = due;
            samples += 1;
        }
        assert_eq!(previous - start, Duration::from_millis(105));
        assert_eq!(samples, 6);
        assert!(scene.at_rest());
    }

    #[test]
    fn late_publication_still_schedules_the_fully_faded_frame_once() {
        let mut scene = SmoothScene::default();
        let now = Instant::now();
        let period = Duration::from_millis(11);
        change(&mut scene, &[CaptionBlock::new("a", "A")]);
        let end = now + Duration::from_secs(1);
        scene.set_expirations([Some(end), None]);
        scene.accept(scene.sample(now), now);
        assert!(scene.at_rest());
        assert_eq!(scene.deadline(), None);
        assert_eq!(scene.next_due(period), Some(end - Duration::from_millis(129)));
        let partial = scene.sample(end - Duration::from_millis(5));
        assert!(partial.alpha[0] > 0. && partial.alpha[0] < 1.);
        scene.accept(partial, end + period);
        assert_eq!(scene.next_due(period), Some(end));
        let hidden = scene.sample(end + period);
        assert_eq!(hidden.alpha[0], 0.);
        scene.accept(hidden, end + period);
        assert_eq!(scene.next_due(period), None);
        assert!(!scene.at_rest());
        scene.set_expirations([None; 2]);
        assert_eq!(scene.next_due(period), Some(end + period));
        scene.accept(scene.sample(end + period), end + period);
        assert!(scene.at_rest());
        assert_eq!(scene.next_due(period), None);
    }

    #[test]
    fn settling_mid_push_keeps_expiry_and_future_retargeting() {
        let mut scene = SmoothScene::default();
        let now = Instant::now();
        let period = Duration::from_millis(11);
        let blocks = [CaptionBlock::new("a", "A"), CaptionBlock::new("b", "B")];
        change(&mut scene, &[CaptionBlock::new("a", "A").with_slot(1, 0.)]);
        scene.accept(scene.sample(now), now);
        change(&mut scene, &blocks);
        scene.set_expirations([Some(now + Duration::from_millis(200)), None]);
        scene.accept(scene.sample(now), now + period);
        assert!(scene.deadline().is_some());
        scene.settle_canonical();
        let pose = scene.sample(now + Duration::from_millis(130));
        assert_eq!(pose.shifts, [0.; 2]);
        assert_eq!(pose.alpha, [0.5, 1.]);
        assert_eq!(scene.deadline(), None);
        scene.accept(pose, now + Duration::from_millis(130));
        change(&mut scene, &[blocks[1].clone().with_slot(1, 0.)]);
        assert_eq!(scene.sample(now + Duration::from_millis(131)).shifts[0], 0.);
        change(&mut scene, &[blocks[1].clone(), CaptionBlock::new("c", "C")]);
        assert!(scene.sample(now + Duration::from_millis(132)).shifts[0] > 0.);
    }

    #[test]
    fn expiry_during_a_push_does_not_split_touching_ink() {
        let mut scene = SmoothScene::default();
        let now = Instant::now();
        let mut blocks = [CaptionBlock::new("a", "A"), CaptionBlock::new("b", "B")];
        change(&mut scene, &[CaptionBlock::new("a", "A").with_slot(1, 0.)]);
        scene.accept(scene.sample(now), now);
        let g = Geometry::new(1.);
        g.place(&mut blocks);
        let ink = [Some((30, g.pitch)), Some((g.pitch, g.pitch * 2))];
        scene.change_turns(&blocks, g, ink, false, true);
        scene.set_expirations([Some(now + Duration::from_millis(30)), None]);
        scene.accept(scene.sample(now), now);
        let end = now + Duration::from_millis(30);
        assert_eq!(scene.next_due(Duration::from_millis(40)), Some(end));
        let survivor_shift = scene.sample(end).shifts[1];
        assert_ne!(survivor_shift, 0.);
        change(&mut scene, &blocks[1..]);
        let next = scene.sample(end);
        assert_eq!(next.shifts[0], survivor_shift);
        assert_eq!(next.alpha[0], 1.);
    }
}
