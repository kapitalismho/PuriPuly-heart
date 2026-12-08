use crate::{CaptionBlock, CaptionChannel, CaptionLayoutPolicy, CaptionPresentation};
use std::time::Duration;
use tokio::time::Instant;

pub const WIDTH: u32 = 3072;
pub const SCALE: f32 = 0.75;
pub const DURATION_MS: u64 = 220;
pub const CONTRACT: &str = "basic-scroll-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub height: u32,
    pub capacity: u32,
    pub pitch: i32,
    pub top: i32,
}

impl Geometry {
    pub fn new(scale: f32) -> Self {
        let policy = CaptionLayoutPolicy::default();
        let height_for = |text_scale| {
            let (_, h) = policy.surface_size_for_presentation(&CaptionPresentation {
                text_scale,
                ..Default::default()
            });
            (h as f32 * SCALE).round() as u32
        };
        let height = height_for(scale);
        let capacity = height_for(1.2).max(height);
        let block = policy.measured_block_height_px(true, scale, 1.0) * SCALE;
        let pitch = (block + policy.block_spacing() as f32 * SCALE).round() as i32;
        Self {
            height,
            capacity,
            pitch,
            top: ((height as f32 - block - pitch as f32) / 2.).round() as i32,
        }
    }

    pub fn anchor(self, count: usize, index: usize, peer: bool) -> (usize, i32) {
        let slot = if count == 1 && peer { 1 } else { index };
        let rows = if count == 1 && !peer {
            self.pitch / 2 + self.pitch % 2
        } else {
            slot as i32 * self.pitch
        };
        (slot, self.top + rows)
    }

    pub fn place(self, blocks: &mut [CaptionBlock]) {
        let count = blocks.len();
        for (i, b) in blocks.iter_mut().enumerate() {
            let (slot, y) = self.anchor(count, i, b.channel == Some(CaptionChannel::PeerChannel));
            b.slot_index = slot;
            b.slot_top_px = y as f32 / SCALE;
            b.slot_assigned = true;
        }
    }

    pub fn atlas_rows(self) -> u32 {
        u32::try_from(self.period() + i64::from(self.capacity) + 2).expect("admitted atlas extent")
    }
    pub fn period(self) -> i64 {
        2 * i64::from(self.capacity) + 2
    }
    pub fn ink_rows(self) -> u32 {
        self.capacity + (self.capacity - self.height)
    }
    pub fn check_atlas_extent(self, limit: u32) -> Result<(), crate::CaptionRenderError> {
        let required = self.period() + i64::from(self.capacity) + 2;
        if required > i64::from(limit) {
            return Err(crate::CaptionRenderError::ScrollAtlasExtent {
                rows: required,
                limit,
                viewport: self.height,
            });
        }
        Ok(())
    }
    fn visible_shift(self, shift: f64, (top, bottom): (i32, i32)) -> f64 {
        let lower = -f64::from(bottom);
        let upper = f64::from(self.height) - f64::from(top);
        if shift < lower {
            lower - (lower - shift).fract()
        } else if shift > upper {
            upper + (shift - upper).fract()
        } else {
            shift
        }
    }
    pub fn uv(self, row: f64) -> [f32; 4] {
        let h = self.atlas_rows() as f32;
        [
            0.,
            (row + 1.) as f32 / h,
            1.,
            (row + 1. + f64::from(self.height)) as f32 / h,
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Anchor {
    channel: Option<CaptionChannel>,
    key: String,
    appearance: u64,
    y: i64,
}
impl Anchor {
    fn matches(&self, b: &CaptionBlock) -> bool {
        self.channel == b.channel
            && self.key == b.occupant_key
            && self.appearance == b.occupant_generation
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OldCropAlignment {
    pub before_row: f64,
    pub aligned_row: f64,
    pub delta_rows: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScrollScene {
    anchors: Vec<Anchor>,
    pub(crate) geometry: Option<Geometry>,
    ink: (i32, i32),
    pub origin: u32,
    pub requested_row: f64,
    pub shift: f64,
    distance: f64,
    pub started: Option<Instant>,
    pub next_due: Option<Instant>,
    pub buffer: usize,
    restart: bool,
    handoff_row: f64,
    canonical_cut: bool,
}

impl ScrollScene {
    pub fn retire_missing(
        &mut self,
        mut retained: impl FnMut(Option<CaptionChannel>, &str, u64) -> bool,
    ) {
        self.anchors
            .retain(|a| retained(a.channel, &a.key, a.appearance));
        if self.anchors.is_empty() {
            self.cancel_motion();
        }
    }

    pub fn cancel_motion(&mut self) {
        self.anchors.clear();
        self.started = None;
        self.next_due = None;
    }

    pub fn prepare(&self, blocks: &[CaptionBlock], geometry: Geometry, animate: bool) -> Self {
        let y = |b: &CaptionBlock| (b.slot_top_px * SCALE).round() as i64;
        let survivor = blocks.iter().find_map(|b| {
            self.anchors
                .iter()
                .find(|a| a.matches(b))
                .map(|a| a.y - y(b))
        });
        let anchors = blocks
            .iter()
            .map(|b| Anchor {
                channel: b.channel,
                key: b.occupant_key.clone(),
                appearance: b.occupant_generation,
                y: y(b),
            })
            .collect();
        let mut scene = Self {
            anchors,
            geometry: Some(geometry),
            ink: self.ink,
            origin: self.origin,
            requested_row: self.requested_row,
            shift: self.shift,
            distance: self.distance,
            started: self.started,
            next_due: self.next_due,
            buffer: self.buffer ^ 1,
            restart: false,
            handoff_row: self.requested_row,
            canonical_cut: false,
        };
        if !animate || self.geometry != Some(geometry) || survivor.is_none() {
            scene.started = None;
            scene.next_due = None;
            scene.shift = 0.;
        } else if let Some(delta) = survivor.filter(|d| *d != 0) {
            scene.shift = self.shift + delta as f64;
            scene.distance = scene.shift;
            scene.started = None;
            scene.next_due = None;
            scene.restart = scene.shift != 0.;
        }
        scene.align_ink(geometry, (0, geometry.height as i32));
        scene
    }
    pub(crate) fn settle_canonical(&mut self) {
        self.canonical_cut = true;
        self.requested_row = self.handoff_row;
        self.shift = 0.;
        self.distance = 0.;
        self.started = None;
        self.next_due = None;
        self.restart = false;
    }
    pub fn align_old_crop<E>(
        &self,
        prior: &mut Self,
        request: impl FnOnce(Geometry, f64) -> Result<(), E>,
    ) -> Result<Option<OldCropAlignment>, E> {
        if !self.canonical_cut
            || self.geometry != prior.geometry
            || self.requested_row == prior.requested_row
        {
            return Ok(None);
        }
        let g = self
            .geometry
            .expect("prepared canonical scene has geometry");
        let period = g.period() as f64;
        let before = prior.requested_row;
        let delta = (self.requested_row - before + period / 2.).rem_euclid(period) - period / 2.;
        request(g, self.requested_row)?;
        prior.requested_row = self.requested_row;
        prior.shift -= delta;
        Ok(Some(OldCropAlignment {
            before_row: before,
            aligned_row: self.requested_row,
            delta_rows: delta,
        }))
    }
    pub(crate) fn align_ink(&mut self, geometry: Geometry, ink: (i32, i32)) {
        self.ink = ink;
        let period = geometry.period() as f64;
        let shift = geometry.visible_shift(self.shift, ink);
        self.origin = (self.requested_row + shift).round().rem_euclid(period) as u32;
        self.requested_row = (f64::from(self.origin) - shift).rem_euclid(period);
    }
    pub fn empty_alias(&self, shift: f64) -> bool {
        self.geometry
            .is_some_and(|g| g.visible_shift(shift, self.ink) != shift)
    }

    pub fn published(&mut self, now: Instant, period: Duration) {
        if self.restart {
            self.restart = false;
            self.started = Some(now);
            self.next_due = Some(now + period.min(Duration::from_millis(DURATION_MS)));
        } else if self.next_due.is_some_and(|due| due <= now) {
            self.sample(now, period);
        }
    }

    pub fn sample(&mut self, now: Instant, period: Duration) -> Option<f64> {
        let start = self.started?;
        let elapsed = now.saturating_duration_since(start).as_secs_f64() * 1000.;
        let geometry = self.geometry?;
        self.shift = (1. - progress(elapsed)) * self.distance;
        if elapsed >= DURATION_MS as f64 {
            self.started = None;
            self.next_due = None;
        } else {
            self.next_due = Some((now + period).min(start + Duration::from_millis(DURATION_MS)));
        }
        let row = (f64::from(self.origin) - geometry.visible_shift(self.shift, self.ink))
            .rem_euclid(geometry.period() as f64);
        let changed = row != self.requested_row;
        self.requested_row = row;
        changed.then_some(row)
    }
}

pub fn progress(elapsed_ms: f64) -> f64 {
    let x = elapsed_ms / DURATION_MS as f64;
    if x <= 0. {
        return 0.;
    }
    if x >= 1. {
        return 1.;
    }
    let axis = |t: f64, a: f64, b: f64| {
        let s = 1. - t;
        3. * s * s * t * a + 3. * s * t * t * b + t * t * t
    };
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..35 {
        let t = (lo + hi) * 0.5;
        if axis(t, 0.215, 0.355) < x {
            lo = t;
        } else {
            hi = t;
        }
    }
    axis((lo + hi) * 0.5, 0.61, 1.)
}
