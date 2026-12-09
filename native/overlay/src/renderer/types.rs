use crate::readings::CaptionReadings;
use thiserror::Error;

#[cfg(windows)]
use windows::Win32::Graphics::DirectWrite::DWRITE_FONT_WEIGHT;

use super::font_resolver::{FontLanguageBucket, FontSource, FontWeight, TextStyleKey};

pub(crate) const DEFAULT_SURFACE_WIDTH_PX: u32 = 4096;
pub(crate) const DEFAULT_SURFACE_HEIGHT_PX: u32 = 1056;
pub(crate) const DEFAULT_HORIZONTAL_PADDING_PX: u32 = 48;
pub(crate) const DEFAULT_VERTICAL_PADDING_PX: u32 = 40;
pub(crate) const DEFAULT_PRIMARY_LINE_HEIGHT_PX: u32 = 150;
pub(crate) const DEFAULT_SECONDARY_LINE_HEIGHT_PX: u32 = 104;
pub(crate) const DEFAULT_BLOCK_SPACING_PX: u32 = 36;
pub(crate) const DEFAULT_STRIP_HORIZONTAL_PADDING_PX: u32 = 24;
pub(crate) const DEFAULT_STRIP_VERTICAL_PADDING_PX: u32 = 32;
pub(crate) const DEFAULT_AVERAGE_GLYPH_ADVANCE_RATIO: f32 = 80.0 / 140.0;
pub(crate) const DEFAULT_FONT_SIZE_PX: f32 = 132.0;
// 132.0 * (80.0 / 140.0) = 75.43; truncating keeps fallback metrics close to the baseline ratio.
pub(crate) const DEFAULT_AVERAGE_GLYPH_ADVANCE_PX: u32 =
    (DEFAULT_FONT_SIZE_PX * DEFAULT_AVERAGE_GLYPH_ADVANCE_RATIO) as u32;
pub(crate) const SECONDARY_FONT_SCALE: f32 = 0.62;
pub(crate) const PRIMARY_SECONDARY_GAP_PX: f32 = 30.0;
pub(crate) const TEXT_OUTLINE_OVERHANG_PX: f32 = 5.0;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const SELF_TEXT_FILL_COLOR: (f32, f32, f32, f32) = (1.0, 1.0, 1.0, 1.0);
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const PEER_TEXT_FILL_COLORS: [(f32, f32, f32, f32); 5] = [
    (180.0 / 255.0, 180.0 / 255.0, 180.0 / 255.0, 1.0),
    (1.0, 215.0 / 255.0, 0.0, 1.0),
    (64.0 / 255.0, 219.0 / 255.0, 1.0, 1.0),
    (1.0, 127.0 / 255.0, 92.0 / 255.0, 1.0),
    (117.0 / 255.0, 147.0 / 255.0, 1.0, 1.0),
];
pub(crate) const SPEAKER_DIVIDER_WIDTH_PX: f32 = 1320.0;
pub(crate) const SPEAKER_DIVIDER_FILL_HEIGHT_PX: f32 = 8.0;
pub(crate) const SPEAKER_DIVIDER_OUTLINE_PX: f32 = 2.0;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const SPEAKER_DIVIDER_FILL_COLOR: (f32, f32, f32, f32) =
    (230.0 / 255.0, 230.0 / 255.0, 230.0 / 255.0, 1.0);
#[cfg(windows)]
pub(crate) const TEXT_OUTLINE_COLOR: (f32, f32, f32, f32) = (0.0, 0.0, 0.0, 1.0);
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const TEXT_OUTLINE_OFFSETS_PX: [(f32, f32); 4] =
    [(-5.0, 0.0), (5.0, 0.0), (0.0, -5.0), (0.0, 5.0)];

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CaptionRenderError {
    #[error("renderer init failed: {0}")]
    Init(String),
    #[error("hardware device failed: {0}")]
    HardwareDevice(String),
    #[error("renderer draw failed: {0}")]
    Draw(String),
    #[error("native renderer failure: {0}")]
    Native(crate::runtime_diagnostics::NativeFailure),
    #[error("Basic scroll viewport/column texture extent 3072x{rows} exceeds D3D texture axis limit {limit} (viewport height {viewport})")]
    ScrollViewportExtent {
        rows: i64,
        limit: u32,
        viewport: u32,
    },
}

impl CaptionRenderError {
    pub(crate) fn frame_failure(&self) -> crate::runtime_diagnostics::NativeFailure {
        match self {
            Self::ScrollViewportExtent { .. } => self.native_failure(),
            _ => self.native_failure().at("render_frame"),
        }
    }

    pub fn native_failure(&self) -> crate::runtime_diagnostics::NativeFailure {
        use crate::runtime_diagnostics::NativeFailure;
        match self {
            Self::Init(_) => NativeFailure::new("renderer_init", None),
            Self::HardwareDevice(_) => NativeFailure::new("hardware_device", None),
            Self::Draw(_) => NativeFailure::new("draw", None),
            Self::ScrollViewportExtent { .. } => NativeFailure::new("scroll_viewport_extent", None),
            Self::Native(failure) => *failure,
        }
    }

    #[cfg(windows)]
    pub fn from_windows(stage: &'static str, error: windows::core::Error) -> Self {
        Self::Native(crate::runtime_diagnostics::NativeFailure::new(
            stage,
            Some(error.code().0),
        ))
    }
}

#[cfg(all(windows, test))]
#[test]
fn native_renderer_failure_preserves_hresult_without_private_prose() {
    let error = CaptionRenderError::from_windows(
        "draw",
        windows::core::Error::new(
            windows::core::HRESULT(-2005270523),
            "private-path-token-body",
        ),
    );
    let value = serde_json::to_value(error.native_failure()).unwrap();
    assert_eq!(value["native_stage"], "draw");
    assert_eq!(value["native_code"], -2005270523);
    assert!(!value.to_string().contains("private"));
}

#[derive(Debug, Clone, PartialEq)]
pub struct CaptionBlock {
    pub id: String,
    pub occupant_key: String,
    pub occupant_generation: u64,
    pub primary_text: String,
    pub secondary_text: String,
    pub secondary_enabled: bool,
    pub primary_language: Option<String>,
    pub secondary_language: Option<String>,
    pub readings: CaptionReadings,
    pub block_variant: CaptionBlockVariant,
    pub channel: Option<CaptionChannel>,
    pub speaker_style: SpeakerStyle,
    pub opacity: f32,
    pub offset_y_px: f32,
    pub height_scale: f32,
    pub slot_index: usize,
    pub slot_top_px: f32,
    pub slot_assigned: bool,
    pub(crate) fit_scales: Option<CaptionFitScales>,
    pub(crate) main_slide_remaining: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CaptionFitScales {
    pub primary: f32,
    pub secondary: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CaptionBlockVariant {
    ActiveSelf,
    // Reserved compatibility/fallback variant; normal peer product rendering is
    // driven by translated finalized rows rather than source-only active_peer.
    ActivePeer,
    Finalized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CaptionChannel {
    SelfChannel,
    PeerChannel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpeakerStyle {
    Gray,
    Gold,
    Cyan,
    Coral,
    Blue,
}

impl SpeakerStyle {
    pub fn from_token(token: Option<&str>) -> Self {
        match token {
            Some("gold") => Self::Gold,
            Some("cyan") => Self::Cyan,
            Some("coral") => Self::Coral,
            Some("blue") => Self::Blue,
            _ => Self::Gray,
        }
    }

    pub(crate) fn palette_index(self) -> usize {
        match self {
            Self::Gray => 0,
            Self::Gold => 1,
            Self::Cyan => 2,
            Self::Coral => 3,
            Self::Blue => 4,
        }
    }
}

impl CaptionBlock {
    pub fn reading_eligible(&self) -> bool {
        self.readings
            .eligible(&self.primary_text, self.secondary_enabled)
    }

    pub fn new(id: impl Into<String>, primary_text: impl Into<String>) -> Self {
        let id = id.into();
        Self {
            occupant_key: id.clone(),
            occupant_generation: 0,
            id,
            primary_text: primary_text.into(),
            secondary_text: String::new(),
            secondary_enabled: true,
            primary_language: None,
            secondary_language: None,
            readings: CaptionReadings::default(),
            block_variant: CaptionBlockVariant::Finalized,
            channel: None,
            speaker_style: SpeakerStyle::Gray,
            opacity: 1.0,
            offset_y_px: 0.0,
            height_scale: 1.0,
            slot_index: 0,
            slot_top_px: 0.0,
            slot_assigned: false,
            fit_scales: None,
            main_slide_remaining: 0.0,
        }
    }

    pub fn with_occupant(mut self, occupant_key: impl Into<String>, generation: u64) -> Self {
        self.occupant_key = occupant_key.into();
        self.occupant_generation = generation;
        self
    }

    pub fn with_secondary_text(
        mut self,
        secondary_text: impl Into<String>,
        secondary_enabled: bool,
    ) -> Self {
        self.secondary_text = secondary_text.into();
        self.secondary_enabled = secondary_enabled;
        self
    }

    pub fn with_primary_language(mut self, language: impl Into<String>) -> Self {
        let language = language.into();
        self.primary_language = clean_language_option(language);
        self
    }

    pub fn with_secondary_language(mut self, language: impl Into<String>) -> Self {
        let language = language.into();
        self.secondary_language = clean_language_option(language);
        self
    }

    pub fn with_language_metadata(
        mut self,
        primary_language: Option<String>,
        secondary_language: Option<String>,
    ) -> Self {
        self.primary_language = primary_language.and_then(clean_language_option);
        self.secondary_language = secondary_language.and_then(clean_language_option);
        self
    }
    pub fn with_readings(mut self, readings: CaptionReadings) -> Self {
        self.readings = readings;
        self
    }

    pub fn with_variant(mut self, block_variant: CaptionBlockVariant) -> Self {
        self.block_variant = block_variant;
        self
    }

    pub fn with_channel(mut self, channel: CaptionChannel) -> Self {
        self.channel = Some(channel);
        self
    }

    pub fn with_speaker_style(mut self, speaker_style: SpeakerStyle) -> Self {
        self.speaker_style = speaker_style;
        self
    }
    pub fn with_visual_state(mut self, opacity: f32, offset_y_px: f32, height_scale: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self.offset_y_px = offset_y_px;
        self.height_scale = height_scale.clamp(0.35, 4.0);
        self
    }

    pub fn with_slot(mut self, slot_index: usize, slot_top_px: f32) -> Self {
        self.slot_index = slot_index;
        self.slot_top_px = slot_top_px;
        self.slot_assigned = true;
        self
    }

    pub fn has_drawable_text(&self) -> bool {
        has_drawable_caption_text(
            &self.primary_text,
            &self.secondary_text,
            self.secondary_enabled,
        )
    }
}

pub(crate) fn has_drawable_caption_text(
    primary: &str,
    secondary: &str,
    secondary_enabled: bool,
) -> bool {
    !primary.trim().is_empty() || (secondary_enabled && !secondary.trim().is_empty())
}

fn clean_language_option(language: String) -> Option<String> {
    let trimmed = language.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockBounds {
    pub left_px: f32,
    pub top_px: f32,
    pub right_px: f32,
    pub bottom_px: f32,
}

impl BlockBounds {
    pub fn new(left_px: f32, top_px: f32, right_px: f32, bottom_px: f32) -> Self {
        Self {
            left_px,
            top_px,
            right_px,
            bottom_px,
        }
    }

    pub fn center_x(&self) -> f32 {
        (self.left_px + self.right_px) * 0.5
    }

    pub fn translate(self, offset_x: f32, offset_y: f32) -> Self {
        Self::new(
            self.left_px + offset_x,
            self.top_px + offset_y,
            self.right_px + offset_x,
            self.bottom_px + offset_y,
        )
    }

    pub fn scale_y_from_top(self, scale_y: f32) -> Self {
        Self::new(
            self.left_px,
            self.top_px,
            self.right_px,
            self.top_px + (self.bottom_px - self.top_px) * scale_y,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisualBounds {
    pub left_px: f32,
    pub top_px: f32,
    pub right_px: f32,
    pub bottom_px: f32,
}

impl VisualBounds {
    pub fn new(left_px: f32, top_px: f32, right_px: f32, bottom_px: f32) -> Self {
        Self {
            left_px,
            top_px,
            right_px,
            bottom_px,
        }
    }

    pub fn as_block_bounds(self) -> BlockBounds {
        BlockBounds::new(self.left_px, self.top_px, self.right_px, self.bottom_px)
    }

    pub fn translate(self, offset_x: f32, offset_y: f32) -> Self {
        Self::new(
            self.left_px + offset_x,
            self.top_px + offset_y,
            self.right_px + offset_x,
            self.bottom_px + offset_y,
        )
    }

    pub fn scale_y_from_top(self, top_px: f32, scale_y: f32) -> Self {
        Self::new(
            self.left_px,
            top_px + (self.top_px - top_px) * scale_y,
            self.right_px,
            top_px + (self.bottom_px - top_px) * scale_y,
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CaptionLineLayout {
    pub text: String,
    pub role: LineRole,
    pub visual_bounds: VisualBounds,
    pub width_px: f32,
    pub origin_x: f32,
    pub origin_y: f32,
    pub font_size_px: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DamageBand {
    pub top_px: f32,
    pub bottom_px: f32,
}

impl DamageBand {
    pub fn from_bounds<I>(bounds: I) -> Option<Self>
    where
        I: IntoIterator<Item = BlockBounds>,
    {
        let mut iter = bounds.into_iter();
        let first = iter.next()?;
        let mut top_px = first.top_px;
        let mut bottom_px = first.bottom_px;

        for bounds in iter {
            top_px = top_px.min(bounds.top_px);
            bottom_px = bottom_px.max(bounds.bottom_px);
        }

        Some(Self { top_px, bottom_px })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisibleCaptionBlock {
    pub id: String,
    pub channel: Option<CaptionChannel>,
    pub speaker_style: SpeakerStyle,
    pub block_variant: CaptionBlockVariant,
    pub primary_lines: Vec<CaptionLineLayout>,
    pub secondary_line: Option<CaptionLineLayout>,
    pub reading_lines: Vec<CaptionLineLayout>,
    pub secondary_reserved: bool,
    pub bounds: BlockBounds,
    pub visual_bounds: VisualBounds,
    pub content_width_px: f32,
    pub opacity: f32,
    pub truncated_primary: bool,
    pub truncated_secondary: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerDividerBand {
    pub left_px: f32,
    pub top_px: f32,
    pub right_px: f32,
    pub bottom_px: f32,
}

impl SpeakerDividerBand {
    pub(crate) fn centered(center_x_px: f32, center_y_px: f32) -> Self {
        let height_px = SPEAKER_DIVIDER_FILL_HEIGHT_PX + SPEAKER_DIVIDER_OUTLINE_PX * 2.0;
        let top_px = (center_y_px - height_px * 0.5).round();
        let left_px = (center_x_px - SPEAKER_DIVIDER_WIDTH_PX * 0.5).round();
        Self {
            left_px,
            top_px,
            right_px: left_px + SPEAKER_DIVIDER_WIDTH_PX,
            bottom_px: top_px + height_px,
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn fill_band(self) -> Self {
        Self {
            left_px: self.left_px + SPEAKER_DIVIDER_OUTLINE_PX,
            top_px: self.top_px + SPEAKER_DIVIDER_OUTLINE_PX,
            right_px: self.right_px - SPEAKER_DIVIDER_OUTLINE_PX,
            bottom_px: self.bottom_px - SPEAKER_DIVIDER_OUTLINE_PX,
        }
    }

    pub(crate) fn as_block_bounds(self) -> BlockBounds {
        BlockBounds {
            left_px: self.left_px,
            top_px: self.top_px,
            right_px: self.right_px,
            bottom_px: self.bottom_px,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CaptionLayoutResult {
    pub visible_blocks: Vec<VisibleCaptionBlock>,
    pub dropped_block_ids: Vec<String>,
    pub surface_width_px: u32,
    pub surface_height_px: u32,
    pub damage_band: Option<DamageBand>,
    pub speaker_divider: Option<SpeakerDividerBand>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CaptionPresentation {
    pub background_alpha: f32,
    pub text_scale: f32,
    pub speaker_divider: bool,
}

impl Default for CaptionPresentation {
    fn default() -> Self {
        Self {
            background_alpha: 0.24,
            text_scale: 1.0,
            speaker_divider: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionDebugOverlay {
    label: String,
}

impl CaptionDebugOverlay {
    pub fn new(label: impl Into<String>) -> Option<Self> {
        let label = label.into();
        let trimmed = label.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(Self {
            label: trimmed.chars().take(96).collect(),
        })
    }

    pub fn label(&self) -> &str {
        &self.label
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LineRole {
    Primary,
    Secondary,
    PrimaryReading,
    SecondaryReading,
}

pub type SpacingKey = std::sync::Arc<[(u32, u32, u32, u32)]>;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RetainedLine {
    pub spacing: SpacingKey,
    #[cfg(windows)]
    pub layout: windows::Win32::Graphics::DirectWrite::IDWriteTextLayout,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedLineLayout {
    pub text: String,
    pub role: LineRole,
    pub style_key: TextStyleKey,
    pub style: TextStyleDescriptor,
    pub width_px: f32,
    pub origin_x: f32,
    pub origin_y: f32,
    pub font_size_px: f32,
    pub visual_bounds: VisualBounds,
    pub(crate) retained: Option<RetainedLine>,
    pub(crate) local_origin: (f32, f32),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedBlockLayout {
    pub id: String,
    pub layout_cache_key: LayoutCacheKey,
    pub channel: Option<CaptionChannel>,
    pub speaker_style: SpeakerStyle,
    pub block_variant: CaptionBlockVariant,
    pub primary_lines: Vec<ResolvedLineLayout>,
    pub secondary_line: Option<ResolvedLineLayout>,
    pub reading_lines: Vec<ResolvedLineLayout>,
    pub secondary_reserved: bool,
    pub bounds: BlockBounds,
    pub visual_bounds: VisualBounds,
    pub content_width_px: f32,
    pub opacity: f32,
    pub render_offset_y_px: f32,
    pub render_height_scale: f32,
    pub(crate) main_offset_y_px: f32,
    pub truncated_primary: bool,
    pub truncated_secondary: bool,
}

impl ResolvedBlockLayout {
    pub(crate) fn main_line_role(&self) -> LineRole {
        if self
            .primary_lines
            .iter()
            .any(|line| !line.text.trim().is_empty())
        {
            LineRole::Primary
        } else {
            LineRole::Secondary
        }
    }

    pub(crate) fn moves_with_main(&self, role: LineRole) -> bool {
        let main = self.main_line_role();
        role == main
            || matches!(
                (main, role),
                (LineRole::Primary, LineRole::PrimaryReading)
                    | (LineRole::Secondary, LineRole::SecondaryReading)
            )
    }

    pub(crate) fn rendered_main_bounds(&self) -> impl Iterator<Item = BlockBounds> + '_ {
        self.primary_lines
            .iter()
            .chain(self.secondary_line.iter())
            .chain(&self.reading_lines)
            .filter(move |line| self.moves_with_main(line.role) && !line.text.trim().is_empty())
            .map(|line| {
                line.visual_bounds
                    .as_block_bounds()
                    .translate(0.0, self.main_offset_y_px)
            })
    }

    pub(crate) fn rendered_visual_bounds(&self) -> BlockBounds {
        let mut bounds = self.visual_bounds.as_block_bounds();
        if self.main_offset_y_px != 0.0 {
            for line in self.rendered_main_bounds() {
                bounds.left_px = bounds.left_px.min(line.left_px);
                bounds.top_px = bounds.top_px.min(line.top_px);
                bounds.right_px = bounds.right_px.max(line.right_px);
                bounds.bottom_px = bounds.bottom_px.max(line.bottom_px);
            }
        }
        bounds
    }

    pub fn block_cache_key(&self) -> BlockCacheKey {
        BlockCacheKey {
            lines: self
                .primary_lines
                .iter()
                .chain(self.secondary_line.iter())
                .chain(&self.reading_lines)
                .map(|line| BlockLineKey {
                    text: line.text.clone(),
                    role: line.role,
                    style: line.style_key,
                    size: line.font_size_px.to_bits(),
                    spacing: line.retained.as_ref().map(|r| r.spacing.clone()),
                    origin: (line.local_origin.0.to_bits(), line.local_origin.1.to_bits()),
                })
                .collect(),
            channel: self.channel,
            speaker_style: self.speaker_style,
            block_variant: self.block_variant,
            content_width_bits: self.content_width_px.to_bits(),
            text_scale_key: self.layout_cache_key.text_scale_key,
            secondary_reserved: self.secondary_reserved,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedFrameLayout {
    pub visible_blocks: Vec<ResolvedBlockLayout>,
    pub dropped_block_ids: Vec<String>,
    pub surface_width_px: u32,
    pub surface_height_px: u32,
    pub damage_band: Option<DamageBand>,
    pub speaker_divider: Option<SpeakerDividerBand>,
}

impl From<ResolvedLineLayout> for CaptionLineLayout {
    fn from(value: ResolvedLineLayout) -> Self {
        Self {
            text: value.text,
            role: value.role,
            visual_bounds: value.visual_bounds,
            width_px: value.width_px,
            origin_x: value.origin_x,
            origin_y: value.origin_y,
            font_size_px: value.font_size_px,
        }
    }
}

impl From<ResolvedBlockLayout> for VisibleCaptionBlock {
    fn from(value: ResolvedBlockLayout) -> Self {
        Self {
            id: value.id,
            channel: value.channel,
            speaker_style: value.speaker_style,
            block_variant: value.block_variant,
            primary_lines: value.primary_lines.into_iter().map(Into::into).collect(),
            secondary_line: value.secondary_line.map(Into::into),
            reading_lines: value.reading_lines.into_iter().map(Into::into).collect(),
            secondary_reserved: value.secondary_reserved,
            bounds: value.bounds,
            visual_bounds: value.visual_bounds,
            content_width_px: value.content_width_px,
            opacity: value.opacity,
            truncated_primary: value.truncated_primary,
            truncated_secondary: value.truncated_secondary,
        }
    }
}

impl From<ResolvedFrameLayout> for CaptionLayoutResult {
    fn from(value: ResolvedFrameLayout) -> Self {
        Self {
            visible_blocks: value.visible_blocks.into_iter().map(Into::into).collect(),
            dropped_block_ids: value.dropped_block_ids,
            surface_width_px: value.surface_width_px,
            surface_height_px: value.surface_height_px,
            damage_band: value.damage_band,
            speaker_divider: value.speaker_divider,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LayoutCacheKey {
    pub primary_text: String,
    pub secondary_text: String,
    pub readings: CaptionReadings,
    pub primary_style_key: TextStyleKey,
    pub secondary_style_key: TextStyleKey,
    pub channel: Option<CaptionChannel>,
    pub speaker_style: SpeakerStyle,
    pub block_variant: CaptionBlockVariant,
    pub secondary_enabled: bool,
    pub secondary_reserved: bool,
    pub primary_font_size_key: u32,
    pub secondary_font_size_key: u32,
    pub content_width_key: u32,
    pub text_scale_key: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LineCacheKey {
    pub text: String,
    pub role: LineRole,
    pub spacing: Option<SpacingKey>,
    pub style_key: TextStyleKey,
    pub channel: Option<CaptionChannel>,
    pub speaker_style: SpeakerStyle,
    pub block_variant: CaptionBlockVariant,
    pub font_size_key: u32,
    pub content_width_key: u32,
    pub text_scale_key: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlockLineKey {
    text: String,
    role: LineRole,
    style: TextStyleKey,
    size: u32,
    spacing: Option<SpacingKey>,
    origin: (u32, u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlockCacheKey {
    pub lines: Vec<BlockLineKey>,
    pub channel: Option<CaptionChannel>,
    pub speaker_style: SpeakerStyle,
    pub block_variant: CaptionBlockVariant,
    pub content_width_bits: u32,
    pub text_scale_key: u32,
    pub secondary_reserved: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RenderDiagnostics {
    pub text_format_cache_size: usize,
    pub layout_cache_size: usize,
    pub line_cache_size: usize,
    pub block_cache_size: usize,
    pub text_format_cache_hits: u32,
    pub text_format_cache_misses: u32,
    pub font_warmup_attempts: u32,
    pub font_warmup_failures: u32,
    pub directwrite_layout_success_count: u32,
    pub heuristic_layout_fallback_count: u32,
    pub layout_cache_hits: u32,
    pub layout_cache_misses: u32,
    pub line_cache_hits: u32,
    pub line_cache_misses: u32,
    pub block_cache_hits: u32,
    pub block_cache_misses: u32,
    pub debug_overlay_draw_count: u32,
    pub debug_overlay_clear_count: u32,
    pub style_bucket_source_counts: Vec<StyleBucketSourceCount>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StyleBucketSourceCount {
    pub bucket: FontLanguageBucket,
    pub source: FontSource,
    pub count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextStyleDescriptor {
    pub family_name: String,
    pub weight: FontWeight,
    pub locale: String,
    pub source: FontSource,
    pub bucket: FontLanguageBucket,
    pub style_key: TextStyleKey,
}

impl TextStyleDescriptor {
    pub fn from_parts(
        family_name: impl Into<String>,
        weight: FontWeight,
        locale: impl Into<String>,
        source: FontSource,
        bucket: FontLanguageBucket,
        style_key: TextStyleKey,
    ) -> Self {
        Self {
            family_name: family_name.into(),
            weight,
            locale: locale.into(),
            source,
            bucket,
            style_key,
        }
    }
}

#[cfg(windows)]
#[derive(Debug, Clone)]
pub(crate) struct ResolvedTextStyle {
    pub family_name: String,
    pub weight: DWRITE_FONT_WEIGHT,
    pub locale: String,
    pub source: FontSource,
    pub bucket: FontLanguageBucket,
    pub style_key: TextStyleKey,
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn fill_color_for_channel(
    channel: CaptionChannel,
    style: SpeakerStyle,
) -> (f32, f32, f32, f32) {
    match channel {
        CaptionChannel::SelfChannel => SELF_TEXT_FILL_COLOR,
        CaptionChannel::PeerChannel => PEER_TEXT_FILL_COLORS[style.palette_index()],
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn outline_offsets_px() -> [(f32, f32); 4] {
    TEXT_OUTLINE_OFFSETS_PX
}

#[cfg(windows)]
pub(crate) fn outline_stroke_width_px() -> f32 {
    let offsets = outline_offsets_px();
    offsets[0].0.abs().max(offsets[2].1.abs()) * 2.
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn effective_background_alpha(
    _has_drawable_text: bool,
    _presentation: &CaptionPresentation,
) -> f32 {
    0.0
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn contains_cjk(text: &str) -> bool {
    text.chars().any(|ch| {
        matches!(
            ch as u32,
            0x3040..=0x30ff
                | 0x3400..=0x4dbf
                | 0x4e00..=0x9fff
                | 0xac00..=0xd7af
                | 0xf900..=0xfaff
        )
    })
}
