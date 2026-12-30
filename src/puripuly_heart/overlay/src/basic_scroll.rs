use crate::{CaptionBlock, CaptionLayoutPolicy, CaptionPresentation};

pub const WIDTH: u32 = 3072;
pub const SCALE: f32 = 0.75;
pub const MAX_MOTION_HZ: f32 = 60.;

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
