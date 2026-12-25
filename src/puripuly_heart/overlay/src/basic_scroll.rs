use crate::{CaptionBlock, CaptionChannel, CaptionLayoutPolicy, CaptionPresentation};
use std::{sync::Arc, time::Duration};
use tokio::time::Instant;

pub const WIDTH: u32 = 3072;
pub const SCALE: f32 = 0.75;
pub const DURATION_MS: u64 = 220;
pub const MAX_MOTION_HZ: f32 = 60.;
pub const CONTRACT: &str = "basic-scroll-v2";

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptionOutput {
    #[default]
    Half,
    WideMax,
}

impl CaptionOutput {
    pub fn size(self, rows: u32) -> [u32; 2] {
        let width = match self {
            Self::Half => WIDTH / 2,
            Self::WideMax => WIDTH,
        };
        [width, rows.div_ceil(2)]
    }

    pub fn texel_aspect(self) -> f32 {
        match self {
            Self::Half => 1.0,
            Self::WideMax => 0.5,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub height: u32,
    pub capacity: u32,
    pub pitch: i32,
    pub top: i32,
    pub(crate) reading_region: crate::renderer::ReadingRegion,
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
        let top = ((height as f32 - block - pitch as f32) / 2.).round() as i32;
        let divider_center = (top as f32 + (top + pitch) as f32 + block) / (2. * SCALE);
        Self {
            height,
            capacity,
            pitch,
            top,
            reading_region: crate::renderer::ReadingRegion::new(height, SCALE, divider_center),
        }
    }

    pub fn anchor(self, slot: usize) -> i32 {
        self.top + slot as i32 * self.pitch
    }

    pub fn effective_anchor(self, slot: usize, eligible: bool) -> i32 {
        if eligible {
            self.reading_region.anchor(slot)
        } else {
            self.anchor(slot)
        }
    }

    pub fn place(self, blocks: &mut [CaptionBlock]) {
        let single = blocks.len() == 1;
        for (i, b) in blocks.iter_mut().enumerate() {
            if !single {
                b.slot_index = i;
            }
            b.slot_top_px = self.effective_anchor(b.slot_index, b.reading_eligible()) as f32 / SCALE;
            b.slot_assigned = true;
        }
    }

    pub fn ink_rows(self) -> u32 {
        self.capacity + (self.capacity - self.height)
    }
    pub fn check_viewport_extent(self, limit: u32) -> Result<(), crate::CaptionRenderError> {
        let required = i64::from(self.capacity) * 2 - i64::from(self.height);
        if required > i64::from(limit) {
            return Err(crate::CaptionRenderError::ScrollViewportExtent {
                rows: required,
                limit,
                viewport: self.height,
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Anchor {
    channel: Option<CaptionChannel>,
    key: String,
    appearance: u64,
    slot: usize,
    y: i64,
}
impl Anchor {
    fn matches(&self, b: &CaptionBlock) -> bool {
        self.channel == b.channel
            && self.key == b.occupant_key
            && self.appearance == b.occupant_generation
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScrollScene {
    anchors: Arc<Vec<Anchor>>,
    pub(crate) geometry: Option<Geometry>,
    pub shift: f64,
    distance: f64,
    pub started: Option<Instant>,
    pub next_due: Option<Instant>,
    restart: bool,
}

impl ScrollScene {
    pub fn retire_missing(
        &mut self,
        mut retained: impl FnMut(Option<CaptionChannel>, &str, u64) -> bool,
    ) {
        Arc::make_mut(&mut self.anchors)
            .retain(|a| retained(a.channel, &a.key, a.appearance));
        if self.anchors.is_empty() {
            self.cancel_motion();
        }
    }

    pub fn cancel_motion(&mut self) {
        Arc::make_mut(&mut self.anchors).clear();
        self.started = None;
        self.next_due = None;
    }

    pub fn prepare(&self, blocks: &[CaptionBlock], geometry: Geometry, animate: bool) -> Self {
        let y = |b: &CaptionBlock| (b.slot_top_px * SCALE).round() as i64;
        let survivor = blocks.iter().find_map(|b| {
            self.anchors
                .iter()
                .find(|a| a.matches(b))
                .map(|a| if a.slot == b.slot_index { 0 } else { a.y - y(b) })
        });
        let anchors = blocks
            .iter()
            .map(|b| Anchor {
                channel: b.channel,
                key: b.occupant_key.clone(),
                appearance: b.occupant_generation,
                slot: b.slot_index,
                y: y(b),
            })
            .collect();
        let mut scene = Self {
            anchors: Arc::new(anchors),
            geometry: Some(geometry),
            shift: self.shift,
            distance: self.distance,
            started: self.started,
            next_due: self.next_due,
            restart: false,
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
        scene
    }
    pub fn settle_canonical(&mut self) {
        self.shift = 0.;
        self.distance = 0.;
        self.started = None;
        self.next_due = None;
        self.restart = false;
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.started.map(|t| t + Duration::from_millis(DURATION_MS))
    }

    pub fn published(&mut self, now: Instant, period: Duration) {
        if self.restart {
            self.restart = false;
            self.started = Some(now);
            self.next_due = Some(now + period.min(Duration::from_millis(DURATION_MS)));
        }
    }

    pub fn sample(&mut self, now: Instant, period: Duration) -> Option<f64> {
        let start = self.started?;
        let elapsed = now.saturating_duration_since(start).as_secs_f64() * 1000.;
        self.shift = (1. - progress(elapsed)) * self.distance;
        if elapsed >= DURATION_MS as f64 {
            self.started = None;
            self.next_due = None;
        } else {
            self.next_due = Some((now + period).min(start + Duration::from_millis(DURATION_MS)));
        }
        Some(self.shift)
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
