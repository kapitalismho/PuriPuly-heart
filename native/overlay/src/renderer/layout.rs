#[cfg(windows)]
use super::cache::{BoundedLruCache, LayoutCache, TEXT_FORMAT_CACHE_CAP};
use super::cache::{CachedBlockLayoutTemplate, CachedLineLayoutTemplate};
#[cfg(windows)]
use super::font_resolver::{
    FontLanguageBucket, FontSource, FontWeight, ResolvedFontStyle, WindowsBundledFontCollection,
};
use super::font_resolver::{FontResolver, TextStyleKey};
#[cfg(windows)]
use super::types::RenderDiagnostics;
use super::types::{
    BlockBounds, CaptionBlock, CaptionBlockVariant, CaptionFitScales, CaptionLayoutResult,
    CaptionPresentation, LayoutCacheKey, LineRole, ResolvedBlockLayout, ResolvedFrameLayout,
    ResolvedLineLayout, SpeakerDividerBand, TextStyleDescriptor, VisualBounds,
    DEFAULT_AVERAGE_GLYPH_ADVANCE_PX, DEFAULT_BLOCK_SPACING_PX, DEFAULT_FONT_SIZE_PX,
    DEFAULT_HORIZONTAL_PADDING_PX, DEFAULT_PRIMARY_LINE_HEIGHT_PX,
    DEFAULT_SECONDARY_LINE_HEIGHT_PX, DEFAULT_STRIP_HORIZONTAL_PADDING_PX,
    DEFAULT_STRIP_VERTICAL_PADDING_PX, DEFAULT_SURFACE_HEIGHT_PX, DEFAULT_SURFACE_WIDTH_PX,
    DEFAULT_VERTICAL_PADDING_PX, PRIMARY_SECONDARY_GAP_PX, SECONDARY_FONT_SCALE,
    TEXT_OUTLINE_OVERHANG_PX,
};
#[cfg(windows)]
use std::cell::RefCell;
use unicode_segmentation::UnicodeSegmentation;
#[cfg(windows)]
use windows::core::PCWSTR;
#[cfg(all(windows, test))]
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory2, DWRITE_FACTORY_TYPE_SHARED,
};
#[cfg(windows)]
use windows::Win32::Graphics::DirectWrite::{
    IDWriteFactory, IDWriteFontCollection, IDWriteFontFallback, IDWriteFontFamily,
    IDWriteInlineObject, IDWriteTextFormat, IDWriteTextFormat1, IDWriteTextLayout,
    IDWriteTextLayout2, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT,
    DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD,
    DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_METRICS, DWRITE_TRIMMING,
    DWRITE_TRIMMING_GRANULARITY_CHARACTER, DWRITE_WORD_WRAPPING_NO_WRAP,
};
#[cfg(windows)]
#[path = "compact.rs"]
mod compact;

#[cfg(windows)]
#[path = "ruby.rs"]
mod ruby;

#[cfg(windows)]
const PRIMARY_READING_SCALE: f32 = 22.0 / 41.0;
#[cfg(windows)]
const SECONDARY_READING_SCALE: f32 = 18.0 / 25.0;
#[cfg(windows)]
const LAYOUT_GUIDE_CACHE_CAP: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReadingRegion {
    pub(crate) rows: i32,
    upper: i32,
    lower: i32,
    solo: i32,
    divider_center_bits: u32,
}

impl ReadingRegion {
    pub(crate) fn new(height: u32, raster: f32, divider_center_dip: f32) -> Self {
        let band = SpeakerDividerBand::centered(0., divider_center_dip);
        let upper_end = (band.top_px * raster).floor() as i32;
        let lower_start = (band.bottom_px * raster).ceil() as i32;
        let h = height as i32;
        let rows = upper_end.min(h - lower_start).max(0);
        Self {
            rows,
            upper: (upper_end - rows) / 2,
            lower: lower_start + (h - lower_start - rows) / 2,
            solo: (h - rows + 1) / 2,
            divider_center_bits: divider_center_dip.to_bits(),
        }
    }

    pub(crate) fn anchor(self, slot: usize, solo_self: bool) -> i32 {
        if solo_self {
            self.solo
        } else if slot == 0 {
            self.upper
        } else {
            self.lower
        }
    }

    pub(crate) fn divider_center_dip(self) -> f32 {
        f32::from_bits(self.divider_center_bits)
    }
}
#[cfg(windows)]
use windows_core::Interface;

const MAIN_SLIDE_FONT_FRACTION: f32 = 0.09;

#[cfg(all(test, windows))]
#[path = "update_layout_tests.rs"]
mod update_layout_tests;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionLayoutPolicy {
    preferred_weights: [&'static str; 3],
    latin_face_chain: [&'static str; 3],
    cjk_face_chain: [&'static str; 6],
    channel_uses_color_only: bool,
    show_speaker_labels_by_default: bool,
    visible_window_target_blocks: usize,
    horizontal_padding_px: u32,
    vertical_padding_px: u32,
    primary_line_height_px: u32,
    secondary_line_height_px: u32,
    block_spacing_px: u32,
    strip_horizontal_padding_px: u32,
    strip_vertical_padding_px: u32,
    average_glyph_advance_px: u32,
}

impl Default for CaptionLayoutPolicy {
    fn default() -> Self {
        Self {
            preferred_weights: ["Semibold", "Medium", "Regular"],
            latin_face_chain: ["Noto Sans", "Segoe UI", "DirectWrite system fallback"],
            cjk_face_chain: [
                "Malgun Gothic",
                "Yu Gothic UI",
                "Microsoft YaHei UI",
                "Microsoft JhengHei UI",
                "Segoe UI",
                "DirectWrite system fallback",
            ],
            channel_uses_color_only: true,
            show_speaker_labels_by_default: false,
            visible_window_target_blocks: 2,
            horizontal_padding_px: DEFAULT_HORIZONTAL_PADDING_PX,
            vertical_padding_px: DEFAULT_VERTICAL_PADDING_PX,
            primary_line_height_px: DEFAULT_PRIMARY_LINE_HEIGHT_PX,
            secondary_line_height_px: DEFAULT_SECONDARY_LINE_HEIGHT_PX,
            block_spacing_px: DEFAULT_BLOCK_SPACING_PX,
            strip_horizontal_padding_px: DEFAULT_STRIP_HORIZONTAL_PADDING_PX,
            strip_vertical_padding_px: DEFAULT_STRIP_VERTICAL_PADDING_PX,
            average_glyph_advance_px: DEFAULT_AVERAGE_GLYPH_ADVANCE_PX,
        }
    }
}

impl CaptionLayoutPolicy {
    pub fn preferred_weights(&self) -> Vec<&'static str> {
        self.preferred_weights.to_vec()
    }

    pub fn latin_face_chain(&self) -> &[&'static str] {
        &self.latin_face_chain
    }

    pub fn cjk_face_chain(&self) -> &[&'static str] {
        &self.cjk_face_chain
    }

    pub fn visible_window_target_blocks(&self) -> usize {
        self.visible_window_target_blocks
    }

    pub fn channel_uses_color_only(&self) -> bool {
        self.channel_uses_color_only
    }

    pub fn show_speaker_labels_by_default(&self) -> bool {
        self.show_speaker_labels_by_default
    }

    pub(crate) fn block_spacing(&self) -> u32 {
        self.block_spacing_px
    }

    pub fn default_surface_size(&self) -> (u32, u32) {
        (DEFAULT_SURFACE_WIDTH_PX, DEFAULT_SURFACE_HEIGHT_PX)
    }

    pub(crate) fn surface_size_for_presentation(
        &self,
        presentation: &CaptionPresentation,
    ) -> (u32, u32) {
        let slots = self.visible_window_target_blocks as u32;
        let height_px = self.vertical_padding_px as f32 * 2.0
            + slots as f32 * self.stable_block_height_px(true, presentation.text_scale)
            + slots.saturating_sub(1) as f32 * self.block_spacing_px as f32;
        (
            DEFAULT_SURFACE_WIDTH_PX,
            DEFAULT_SURFACE_HEIGHT_PX.max(height_px.ceil() as u32),
        )
    }

    pub(crate) fn native_reading_region(&self, text_scale: f32) -> ReadingRegion {
        let (_, height) = self.surface_size_for_presentation(&CaptionPresentation {
            text_scale,
            ..Default::default()
        });
        let center = self.vertical_padding_px as f32
            + self.stable_block_height_px(true, text_scale)
            + self.block_spacing_px as f32 * 0.5;
        ReadingRegion::new(height, 1., center)
    }

    pub(crate) fn ordinary_slot_top(&self, slot: usize, scale: f32) -> f32 {
        self.vertical_padding_px as f32
            + slot as f32
                * (self.stable_block_height_px(true, scale) + self.block_spacing_px as f32)
    }

    pub(crate) fn fit_scales_for_block(
        &self,
        block: &CaptionBlock,
        surface_width_px: u32,
        presentation: &CaptionPresentation,
    ) -> CaptionFitScales {
        let width_px = self.content_width_px(surface_width_px);
        let advance_px = DEFAULT_FONT_SIZE_PX * presentation.text_scale.max(0.1);
        CaptionFitScales {
            primary: caption_fit_scale(
                &block.primary_text,
                width_px,
                self.ordinary_primary_budget(block),
                advance_px,
            ),
            secondary: if block.secondary_enabled {
                caption_fit_scale(
                    &block.secondary_text,
                    width_px,
                    1,
                    advance_px * SECONDARY_FONT_SCALE,
                )
            } else {
                1.0
            },
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn strip_horizontal_padding_px(&self) -> u32 {
        self.strip_horizontal_padding_px
    }

    pub fn layout_blocks(
        &self,
        blocks: Vec<CaptionBlock>,
        surface_width_px: u32,
        surface_height_px: u32,
    ) -> CaptionLayoutResult {
        self.layout_blocks_for_presentation(
            blocks,
            surface_width_px,
            surface_height_px,
            &CaptionPresentation::default(),
        )
    }

    pub fn layout_blocks_for_presentation(
        &self,
        blocks: Vec<CaptionBlock>,
        surface_width_px: u32,
        surface_height_px: u32,
        presentation: &CaptionPresentation,
    ) -> CaptionLayoutResult {
        self.resolve_blocks_for_presentation(
            blocks,
            surface_width_px,
            surface_height_px,
            presentation,
        )
        .into()
    }

    pub fn resolve_blocks_for_presentation(
        &self,
        blocks: Vec<CaptionBlock>,
        surface_width_px: u32,
        surface_height_px: u32,
        presentation: &CaptionPresentation,
    ) -> ResolvedFrameLayout {
        let content_width_px = self.content_width_px(surface_width_px);
        let text_scale = presentation.text_scale.max(0.1);
        let strip_left_px = self.horizontal_padding_px as f32;
        let mut top_px = self.vertical_padding_px as f32;
        let mut resolved_blocks = Vec::with_capacity(blocks.len());
        let speaker_divider = self.speaker_divider_band(&blocks, surface_width_px, presentation);
        let resolver = FontResolver::default();

        for mut block in blocks {
            if block.fit_scales.is_none() {
                block.fit_scales =
                    Some(self.fit_scales_for_block(&block, surface_width_px, presentation));
            }
            let primary_style = style_descriptor_for_text(
                &resolver,
                block.primary_language.as_deref(),
                &block.primary_text,
            );
            let secondary_style = style_descriptor_for_text(
                &resolver,
                block.secondary_language.as_deref(),
                &block.secondary_text,
            );
            let layout_cache_key = layout_cache_key_for_block(
                &block,
                content_width_px,
                text_scale,
                primary_style.style_key,
                secondary_style.style_key,
                block.fit_scales.expect("caption fitting resolved"),
            );
            let template = self.build_fallback_block_template(
                &block,
                content_width_px,
                text_scale,
                primary_style,
                secondary_style,
            );
            let stable_block_height_px = template.bounds.bottom_px - template.bounds.top_px;
            let block_top_px = if block.slot_assigned {
                block.slot_top_px
            } else {
                top_px
            };
            resolved_blocks.push(materialize_resolved_block_layout(
                &block,
                layout_cache_key,
                &template,
                strip_left_px,
                block_top_px,
            ));
            if !block.slot_assigned {
                top_px += stable_block_height_px + self.block_spacing_px as f32;
            }
        }

        ResolvedFrameLayout {
            visible_blocks: resolved_blocks,
            dropped_block_ids: Vec::new(),
            surface_width_px,
            surface_height_px,
            damage_band: None,
            speaker_divider,
        }
    }

    pub(super) fn speaker_divider_band(
        &self,
        blocks: &[CaptionBlock],
        surface_width_px: u32,
        presentation: &CaptionPresentation,
    ) -> Option<SpeakerDividerBand> {
        if !presentation.speaker_divider || blocks.len() != 2 {
            return None;
        }
        let upper = blocks
            .iter()
            .find(|block| block.slot_assigned && block.slot_index == 0)?;
        let lower = blocks
            .iter()
            .find(|block| block.slot_assigned && block.slot_index == 1)?;
        let lower_top_px = lower.slot_top_px;
        let upper_bottom_px =
            upper.slot_top_px + self.stable_block_height_px(true, presentation.text_scale);
        let strip_width_px =
            self.content_width_px(surface_width_px) + self.strip_horizontal_padding_px as f32 * 2.0;
        Some(SpeakerDividerBand::centered(
            self.horizontal_padding_px as f32 + strip_width_px * 0.5,
            if upper.reading_eligible() || lower.reading_eligible() {
                self.native_reading_region(presentation.text_scale)
                    .divider_center_dip()
            } else {
                (upper_bottom_px + lower_top_px) * 0.5
            },
        ))
    }

    pub fn measured_block_height_px(
        &self,
        secondary_enabled: bool,
        text_scale: f32,
        height_scale: f32,
    ) -> f32 {
        self.stable_block_height_px(secondary_enabled, text_scale) * height_scale
    }

    pub(crate) fn stable_block_height_px(&self, secondary_enabled: bool, text_scale: f32) -> f32 {
        let primary_lines = if secondary_enabled { 2 } else { 3 };
        let secondary_lines: u32 = if secondary_enabled { 1 } else { 0 };
        let base_height_px = self.strip_vertical_padding_px.saturating_mul(2)
            + primary_lines * self.primary_line_height_px
            + secondary_lines.saturating_mul(self.secondary_line_height_px);
        base_height_px as f32 * text_scale.max(0.1)
    }

    fn reserves_secondary_row(&self, block: &CaptionBlock) -> bool {
        block_reserves_secondary_row(block)
    }

    fn content_width_px(&self, surface_width_px: u32) -> f32 {
        surface_width_px
            .saturating_sub(self.horizontal_padding_px.saturating_mul(2))
            .saturating_sub(self.strip_horizontal_padding_px.saturating_mul(2))
            .max(self.average_glyph_advance_px) as f32
    }

    fn primary_line_budget(&self, block: &CaptionBlock) -> usize {
        if self.reserves_secondary_row(block) || block.readings.primary_visible(&block.primary_text)
        {
            2
        } else {
            3
        }
    }

    fn ordinary_primary_budget(&self, block: &CaptionBlock) -> usize {
        if block.secondary_enabled
            || block.slot_assigned
            || block.block_variant == CaptionBlockVariant::ActivePeer
        {
            2
        } else {
            3
        }
    }

    fn build_fallback_block_template(
        &self,
        block: &CaptionBlock,
        content_width_px: f32,
        text_scale: f32,
        primary_style: TextStyleDescriptor,
        secondary_style: TextStyleDescriptor,
    ) -> CachedBlockLayoutTemplate {
        let content_width_px = content_width_px.max(1.0);
        let secondary_row_reserved = self.reserves_secondary_row(block);
        let primary_budget = self.primary_line_budget(block);
        let fit_scales = block.fit_scales.unwrap_or_else(|| CaptionFitScales {
            primary: caption_fit_scale(
                &block.primary_text,
                content_width_px,
                self.ordinary_primary_budget(block),
                DEFAULT_FONT_SIZE_PX * text_scale,
            ),
            secondary: caption_fit_scale(
                &block.secondary_text,
                content_width_px,
                1,
                DEFAULT_FONT_SIZE_PX * text_scale * SECONDARY_FONT_SCALE,
            ),
        });
        let primary_font_size_px = DEFAULT_FONT_SIZE_PX
            * text_scale
            * if block.reading_eligible() {
                fit_scales.primary.min(0.9)
            } else {
                fit_scales.primary
            };
        let secondary_font_size_px =
            DEFAULT_FONT_SIZE_PX * text_scale * SECONDARY_FONT_SCALE * fit_scales.secondary;
        let primary_line_height_px = self.primary_line_height_px as f32 * text_scale;
        let vertical_padding_px = self.strip_vertical_padding_px as f32 * text_scale;
        let primary_secondary_gap_px = if secondary_row_reserved {
            PRIMARY_SECONDARY_GAP_PX * text_scale
        } else {
            0.0
        };
        let strip_width_px = content_width_px + self.strip_horizontal_padding_px as f32 * 2.0;
        let block_height_px = self.stable_block_height_px(
            secondary_row_reserved || block.reading_eligible(),
            text_scale,
        );
        let local_bounds = BlockBounds::new(0.0, 0.0, strip_width_px, block_height_px);
        let primary_advance_px = self.average_glyph_advance_px as f32
            * text_scale
            * if block.reading_eligible() {
                fit_scales.primary.min(0.9)
            } else {
                fit_scales.primary
            };
        let secondary_advance_px = self.average_glyph_advance_px as f32
            * text_scale
            * SECONDARY_FONT_SCALE
            * fit_scales.secondary;
        let wrapped_primary = wrap_text(
            block.readings.primary_source(&block.primary_text),
            content_width_px,
            primary_advance_px,
        );
        let truncated_primary = wrapped_primary.len() > primary_budget;
        let primary_lines = wrapped_primary
            .into_iter()
            .take(primary_budget)
            .enumerate()
            .map(|(index, text)| {
                let width_px = measure_text_width(&text, primary_advance_px);
                let origin_x = self.strip_horizontal_padding_px as f32
                    + ((content_width_px - width_px).max(0.0) * 0.5);
                let origin_y = vertical_padding_px + index as f32 * primary_line_height_px;
                CachedLineLayoutTemplate {
                    retained: None,
                    visual_bounds: line_visual_bounds(0.0, 0.0, width_px, primary_font_size_px)
                        .translate(origin_x, origin_y),
                    text,
                    role: LineRole::Primary,
                    style_key: primary_style.style_key,
                    style: primary_style.clone(),
                    width_px,
                    origin_x,
                    origin_y,
                    font_size_px: primary_font_size_px,
                }
            })
            .collect::<Vec<_>>();
        let (secondary_text, truncated_secondary) = if block.secondary_enabled {
            ellipsize_text(
                block.readings.secondary_source(&block.secondary_text),
                content_width_px,
                secondary_advance_px,
            )
        } else {
            (None, false)
        };
        let secondary_line = secondary_text.map(|text| {
            let width_px = measure_text_width(&text, secondary_advance_px);
            let origin_x = self.strip_horizontal_padding_px as f32
                + ((content_width_px - width_px).max(0.0) * 0.5);
            let origin_y = vertical_padding_px
                + primary_budget as f32 * primary_line_height_px
                + primary_secondary_gap_px;
            CachedLineLayoutTemplate {
                retained: None,
                visual_bounds: line_visual_bounds(0.0, 0.0, width_px, secondary_font_size_px)
                    .translate(origin_x, origin_y),
                text,
                role: LineRole::Secondary,
                style_key: secondary_style.style_key,
                style: secondary_style,
                width_px,
                origin_x,
                origin_y,
                font_size_px: secondary_font_size_px,
            }
        });
        let local_visual_bounds = block_visual_bounds_from_templates(
            local_bounds,
            &primary_lines,
            secondary_line.as_ref(),
            &[],
        );

        CachedBlockLayoutTemplate {
            primary_lines,
            secondary_line,
            reading_lines: Vec::new(),
            secondary_reserved: secondary_row_reserved,
            bounds: local_bounds,
            visual_bounds: local_visual_bounds,
            content_width_px,
            truncated_primary,
            truncated_secondary,
        }
    }

    #[cfg(windows)]
    fn build_windows_block_template(
        &self,
        engine: &DirectWriteLayoutEngine,
        block: &CaptionBlock,
        content_width_px: f32,
        text_scale: f32,
        prepared: &PreparedWindowsBlockLayout,
    ) -> Result<CachedBlockLayoutTemplate, windows::core::Error> {
        if block.reading_eligible() {
            return compact::prepare(self, engine, block, content_width_px, text_scale, prepared);
        }
        self.shape_windows_block(
            engine,
            block,
            content_width_px,
            text_scale,
            prepared,
            compact::Source::Ordinary,
        )
    }

    #[cfg(windows)]
    fn shape_windows_block(
        &self,
        engine: &DirectWriteLayoutEngine,
        block: &CaptionBlock,
        content_width_px: f32,
        text_scale: f32,
        prepared: &PreparedWindowsBlockLayout,
        source: compact::Source,
    ) -> Result<CachedBlockLayoutTemplate, windows::core::Error> {
        let secondary_row_reserved = self.reserves_secondary_row(block);
        let primary_budget = self.primary_line_budget(block);
        let fit_scales = prepared.fit_scales;
        let ordinary_primary = DEFAULT_FONT_SIZE_PX * text_scale * fit_scales.primary;
        let primary_font_size_px = if block.reading_eligible() {
            ordinary_primary.min(DEFAULT_FONT_SIZE_PX * text_scale * 0.9)
        } else {
            ordinary_primary
        };
        let secondary_font_size_px =
            DEFAULT_FONT_SIZE_PX * text_scale * SECONDARY_FONT_SCALE * fit_scales.secondary;
        let primary_line_height_px = self.primary_line_height_px as f32 * text_scale;
        let vertical_padding_px = self.strip_vertical_padding_px as f32 * text_scale;
        let primary_secondary_gap_px = if secondary_row_reserved {
            PRIMARY_SECONDARY_GAP_PX * text_scale
        } else {
            0.0
        };
        let block_height_px = self.stable_block_height_px(
            secondary_row_reserved || block.reading_eligible(),
            text_scale,
        );
        let local_bounds = BlockBounds::new(
            0.0,
            0.0,
            content_width_px + self.strip_horizontal_padding_px as f32 * 2.0,
            block_height_px,
        );

        let build_line = |(text, measurement): FittedLine,
                          style: &DirectWriteResolvedTextStyle,
                          role,
                          font_size_px,
                          origin_y| {
            let mut measured = match measurement {
                Some(measured) => measured,
                None => engine.measure_centered_line_for_resolved_style(
                    self,
                    style,
                    &text,
                    content_width_px,
                    font_size_px,
                )?,
            };
            let origin_x = self.strip_horizontal_padding_px as f32 + measured.origin_x_px;
            let visual_bounds = measured
                .painted_bounds(engine, font_size_px)?
                .translate(self.strip_horizontal_padding_px as f32, origin_y);
            Ok::<_, windows::core::Error>(CachedLineLayoutTemplate {
                retained: None,
                text,
                role,
                style_key: measured.style_key,
                style: measured.style,
                width_px: measured.width_px,
                origin_x,
                origin_y,
                font_size_px,
                visual_bounds,
            })
        };
        let mut reading_lines = Vec::new();
        let (primary_lines, truncated_primary) =
            if block.readings.primary_visible(&block.primary_text) {
                let rows = ruby::rows(
                    engine,
                    self,
                    content_width_px,
                    ruby::Role {
                        style: &prepared.primary_style,
                        source: if source.projected() {
                            block.readings.primary_source(&block.primary_text)
                        } else {
                            &block.primary_text
                        },
                        spans: if source.projected() {
                            block
                                .readings
                                .primary_readings
                                .as_deref()
                                .unwrap_or_default()
                        } else {
                            &[]
                        },
                        annotate: source == compact::Source::Annotated,
                        role: LineRole::Primary,
                        size: primary_font_size_px,
                        reading_size: ordinary_primary * PRIMARY_READING_SCALE,
                        budget: primary_budget,
                        top: vertical_padding_px,
                        stride: primary_line_height_px,
                    },
                    &mut reading_lines,
                )?;
                (rows.lines, rows.truncated)
            } else {
                let (fitted_primary, truncated_primary) = engine.wrap_primary_text(
                    self,
                    &prepared.primary_style,
                    &block.primary_text,
                    content_width_px,
                    primary_font_size_px,
                    primary_budget,
                )?;
                let primary_lines = fitted_primary
                    .into_iter()
                    .enumerate()
                    .map(|(index, line)| {
                        build_line(
                            line,
                            &prepared.primary_style,
                            LineRole::Primary,
                            primary_font_size_px,
                            vertical_padding_px + index as f32 * primary_line_height_px,
                        )
                    })
                    .collect::<Result<Vec<_>, windows::core::Error>>()?;
                (primary_lines, truncated_primary)
            };

        let (secondary_line, truncated_secondary) = if block.secondary_enabled {
            if block.readings.secondary_visible(block.secondary_enabled) {
                let mut rows = ruby::rows(
                    engine,
                    self,
                    content_width_px,
                    ruby::Role {
                        style: &prepared.secondary_style,
                        source: if source.projected() {
                            block.readings.secondary_source(&block.secondary_text)
                        } else {
                            &block.secondary_text
                        },
                        spans: if source.projected() {
                            block
                                .readings
                                .secondary_readings
                                .as_deref()
                                .unwrap_or_default()
                        } else {
                            &[]
                        },
                        annotate: source == compact::Source::Annotated,
                        role: LineRole::Secondary,
                        size: secondary_font_size_px,
                        reading_size: secondary_font_size_px * SECONDARY_READING_SCALE,
                        budget: 1,
                        top: vertical_padding_px
                            + primary_budget as f32 * primary_line_height_px
                            + primary_secondary_gap_px,
                        stride: 0.0,
                    },
                    &mut reading_lines,
                )?;
                (rows.lines.pop(), rows.truncated)
            } else {
                let (fitted, truncated) = engine.ellipsize_secondary_text(
                    self,
                    &prepared.secondary_style,
                    &block.secondary_text,
                    content_width_px,
                    secondary_font_size_px,
                )?;
                let line = fitted
                    .map(|line| {
                        build_line(
                            line,
                            &prepared.secondary_style,
                            LineRole::Secondary,
                            secondary_font_size_px,
                            vertical_padding_px
                                + primary_budget as f32 * primary_line_height_px
                                + primary_secondary_gap_px,
                        )
                    })
                    .transpose()?;
                (line, truncated)
            }
        } else {
            (None, false)
        };
        let visual_bounds = block_visual_bounds_from_templates(
            local_bounds,
            &primary_lines,
            secondary_line.as_ref(),
            &reading_lines,
        );

        Ok(CachedBlockLayoutTemplate {
            primary_lines,
            secondary_line,
            reading_lines,
            secondary_reserved: secondary_row_reserved,
            bounds: local_bounds,
            visual_bounds,
            content_width_px,
            truncated_primary,
            truncated_secondary,
        })
    }

    #[cfg(windows)]
    pub(crate) fn resolve_blocks_for_presentation_windows_cached(
        &self,
        blocks: &[CaptionBlock],
        surface_width_px: u32,
        surface_height_px: u32,
        presentation: &CaptionPresentation,
        engine: &DirectWriteLayoutEngine,
        mut cache: Option<(&mut LayoutCache, &mut RenderDiagnostics)>,
    ) -> Result<ResolvedFrameLayout, windows::core::Error> {
        let content_width_px = self.content_width_px(surface_width_px);
        let text_scale = presentation.text_scale.max(0.1);
        let strip_left_px = self.horizontal_padding_px as f32;
        let mut top_px = self.vertical_padding_px as f32;
        let mut resolved_blocks = Vec::with_capacity(blocks.len());
        let mut speaker_divider = self.speaker_divider_band(blocks, surface_width_px, presentation);
        if engine.raster != 1. && blocks.iter().any(CaptionBlock::reading_eligible) {
            if let Some(band) = &mut speaker_divider {
                *band = SpeakerDividerBand::centered(
                    (band.left_px + band.right_px) * 0.5,
                    engine.reading_region(self, text_scale).divider_center_dip(),
                );
            }
        }
        let prepared_blocks: Vec<_> = blocks
            .iter()
            .map(|block| {
                let fit_scales = block.fit_scales.unwrap_or_else(|| {
                    self.fit_scales_for_block(block, surface_width_px, presentation)
                });
                let primary_style = engine.resolve_text_style(
                    self,
                    block.primary_language.as_deref(),
                    &block.primary_text,
                );
                let secondary_style = engine.resolve_text_style(
                    self,
                    block.secondary_language.as_deref(),
                    &block.secondary_text,
                );
                let key = layout_cache_key_for_block(
                    block,
                    content_width_px,
                    text_scale,
                    primary_style.style_key,
                    secondary_style.style_key,
                    fit_scales,
                );
                if let Some((cache, diagnostics)) = cache.as_mut() {
                    if cache.contains_key(&key) {
                        diagnostics.layout_cache_hits += 1;
                    } else {
                        diagnostics.layout_cache_misses += 1;
                    }
                }
                PreparedWindowsBlockLayout {
                    key,
                    fit_scales,
                    primary_style,
                    secondary_style,
                }
            })
            .collect();

        for (block, prepared) in blocks.iter().zip(prepared_blocks) {
            let mut materialize = |key, template: &CachedBlockLayoutTemplate| {
                let block_top_px = if block.slot_assigned {
                    block.slot_top_px
                } else {
                    top_px
                };
                let resolved = materialize_resolved_block_layout(
                    block,
                    key,
                    template,
                    strip_left_px,
                    block_top_px,
                );
                if !block.slot_assigned {
                    top_px += template.bounds.bottom_px - template.bounds.top_px
                        + self.block_spacing_px as f32;
                }
                resolved
            };
            let build = || {
                self.build_windows_block_template(
                    engine,
                    block,
                    content_width_px,
                    text_scale,
                    &prepared,
                )
            };
            let resolved = if let Some((cache, _)) = cache.as_mut() {
                if let Some(template) = cache.get(&prepared.key) {
                    materialize(prepared.key, template)
                } else {
                    let template = build()?;
                    let resolved = materialize(prepared.key.clone(), &template);
                    cache.insert(prepared.key, template);
                    resolved
                }
            } else {
                let template = build()?;
                materialize(prepared.key, &template)
            };
            resolved_blocks.push(resolved);
        }

        Ok(ResolvedFrameLayout {
            visible_blocks: resolved_blocks,
            dropped_block_ids: Vec::new(),
            surface_width_px,
            surface_height_px,
            damage_band: None,
            speaker_divider,
        })
    }
}

#[cfg(windows)]
struct PreparedWindowsBlockLayout {
    key: LayoutCacheKey,
    fit_scales: CaptionFitScales,
    primary_style: DirectWriteResolvedTextStyle,
    secondary_style: DirectWriteResolvedTextStyle,
}

#[cfg(windows)]
type FittedLine = (String, Option<MeasuredLine>);

#[cfg(windows)]
#[derive(Debug)]
struct MeasuredLine {
    style_key: TextStyleKey,
    style: TextStyleDescriptor,
    width_px: f32,
    origin_x_px: f32,
    layout: IDWriteTextLayout,
}

pub(super) fn ordinary_paint_height(font_size_px: f32) -> f32 {
    font_size_px * 1.15
}

#[cfg(windows)]
impl MeasuredLine {
    fn painted_bounds(
        &mut self,
        engine: &DirectWriteLayoutEngine,
        font_size_px: f32,
    ) -> Result<VisualBounds, windows::core::Error> {
        unsafe {
            self.layout
                .SetMaxHeight(ordinary_paint_height(font_size_px))?
        };
        Ok(
            super::glyph_run::outlined_bounds(&engine.outline_factory, &self.layout)?
                .unwrap_or(VisualBounds::new(0., 0., 0., 0.)),
        )
    }
}

#[cfg(windows)]
#[derive(Debug, Clone)]
struct DirectWriteResolvedTextStyle {
    family_name: String,
    weight: DWRITE_FONT_WEIGHT,
    locale: String,
    source: FontSource,
    bucket: FontLanguageBucket,
    style_key: TextStyleKey,
    is_style_failure_fallback: bool,
}

#[cfg(windows)]
impl DirectWriteResolvedTextStyle {
    fn from_style(style: ResolvedFontStyle, weight: DWRITE_FONT_WEIGHT) -> Self {
        let style_key = style.style_key();
        Self {
            family_name: style.family_name.to_string(),
            weight,
            locale: style.locale,
            source: style.source,
            bucket: style.bucket,
            style_key,
            is_style_failure_fallback: style.fallback_reason
                == Some(
                    super::font_resolver::FontFallbackReason::DirectWriteStyleResolutionFailure,
                ),
        }
    }

    fn descriptor(&self) -> TextStyleDescriptor {
        TextStyleDescriptor::from_parts(
            self.family_name.clone(),
            font_weight_from_dwrite_weight(self.weight),
            self.locale.clone(),
            self.source,
            self.bucket,
            self.style_key,
        )
    }
}

#[cfg(windows)]
const WRAPPING_BOUNDARY_CAP: usize = 16;
#[cfg(windows)]
const WRAPPING_BOUNDARY_BYTES: usize = 4096;

#[cfg(windows)]
struct WrappingBoundary {
    style_key: TextStyleKey,
    font_size_bits: u32,
    width_bits: u32,
    tested_prefix: String,
    best_end: usize,
}

#[cfg(windows)]
pub(super) struct GuideUnitMap {
    pub layout: IDWriteTextLayout,
    pub ranges: Vec<(std::ops::Range<u32>, std::ops::Range<u32>)>,
}

#[cfg(windows)]
pub(crate) struct DirectWriteLayoutEngine {
    pub(super) diagnostic_guide_units: Option<Box<RefCell<Vec<GuideUnitMap>>>>,
    outline_factory: windows::Win32::Graphics::Direct2D::ID2D1Factory1,
    raster: f32,
    guide_metrics:
        RefCell<BoundedLruCache<(TextStyleKey, u32, u32, compact::Script), compact::Band>>,
    factory: IDWriteFactory,
    system_font_collection: IDWriteFontCollection,
    font_fallback: IDWriteFontFallback,
    font_resolver: FontResolver,
    bundled_font_collection: Option<WindowsBundledFontCollection>,
    measurement_formats: RefCell<BoundedLruCache<(TextStyleKey, u32, i32), IDWriteTextFormat>>,
    wrapping_boundaries: RefCell<Vec<WrappingBoundary>>,
}

#[cfg(windows)]
impl DirectWriteLayoutEngine {
    pub(crate) fn from_shared_resources(
        outline_factory: &windows::Win32::Graphics::Direct2D::ID2D1Factory1,
        raster: f32,
        factory: &IDWriteFactory,
        system_font_collection: &IDWriteFontCollection,
        font_fallback: &IDWriteFontFallback,
        font_resolver: FontResolver,
        bundled_font_collection: Option<WindowsBundledFontCollection>,
    ) -> Self {
        Self {
            diagnostic_guide_units: None,
            outline_factory: outline_factory.clone(),
            raster,
            guide_metrics: RefCell::new(BoundedLruCache::with_capacity(LAYOUT_GUIDE_CACHE_CAP)),
            factory: factory.clone(),
            system_font_collection: system_font_collection.clone(),
            font_fallback: font_fallback.clone(),
            font_resolver,
            bundled_font_collection,
            measurement_formats: RefCell::new(BoundedLruCache::with_capacity(
                TEXT_FORMAT_CACHE_CAP,
            )),
            wrapping_boundaries: RefCell::new(Vec::with_capacity(WRAPPING_BOUNDARY_CAP)),
        }
    }

    #[cfg(test)]
    pub(crate) fn new_for_test() -> Result<Self, windows::core::Error> {
        let factory: IDWriteFactory = unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)? };
        let factory2: IDWriteFactory2 = factory.cast()?;
        let mut collection = None;
        unsafe {
            factory.GetSystemFontCollection(&mut collection, false)?;
        }
        Ok(Self {
            diagnostic_guide_units: None,
            outline_factory: unsafe {
                windows::Win32::Graphics::Direct2D::D2D1CreateFactory(
                    windows::Win32::Graphics::Direct2D::D2D1_FACTORY_TYPE_SINGLE_THREADED,
                    None,
                )?
            },
            raster: 1.,
            guide_metrics: RefCell::new(BoundedLruCache::with_capacity(LAYOUT_GUIDE_CACHE_CAP)),
            factory,
            system_font_collection: collection.expect("system font collection"),
            font_fallback: unsafe { factory2.GetSystemFontFallback()? },
            font_resolver: FontResolver::with_bundle_unavailable(
                "test DirectWrite layout engine uses system fallback resources",
            ),
            bundled_font_collection: None,
            measurement_formats: RefCell::new(BoundedLruCache::with_capacity(
                TEXT_FORMAT_CACHE_CAP,
            )),
            wrapping_boundaries: RefCell::new(Vec::with_capacity(WRAPPING_BOUNDARY_CAP)),
        })
    }

    fn wrap_primary_text(
        &self,
        policy: &CaptionLayoutPolicy,
        style: &DirectWriteResolvedTextStyle,
        text: &str,
        max_width_px: f32,
        font_size_px: f32,
        budget: usize,
    ) -> Result<(Vec<FittedLine>, bool), windows::core::Error> {
        let mut lines = Vec::new();
        let mut truncated = false;
        for paragraph in trim_caption(text).lines() {
            let mut remaining = trim_caption(paragraph);
            if lines.len() == budget {
                truncated = true;
                break;
            }
            if remaining.is_empty() {
                lines.push((String::new(), None));
            }
            while !remaining.is_empty() && lines.len() < budget {
                let (line, measured) = self.longest_fitting_prefix(
                    policy,
                    style,
                    remaining,
                    max_width_px,
                    font_size_px,
                )?;
                if line.is_empty() {
                    break;
                }
                lines.push((line.to_string(), measured));
                remaining = trim_caption_start(&remaining[line.len()..]);
            }
            if !remaining.is_empty() {
                truncated = true;
                break;
            }
        }
        if lines.is_empty() {
            lines.push((String::new(), None));
        }

        Ok((lines, truncated))
    }

    fn ellipsize_secondary_text(
        &self,
        policy: &CaptionLayoutPolicy,
        style: &DirectWriteResolvedTextStyle,
        text: &str,
        max_width_px: f32,
        font_size_px: f32,
    ) -> Result<(Option<FittedLine>, bool), windows::core::Error> {
        let trimmed = trim_caption(text);
        if trimmed.is_empty() {
            return Ok((None, false));
        }
        let first_line = trimmed.lines().next().unwrap_or("");
        if first_line.len() == trimmed.len() {
            let measured = self.measure_centered_line_for_resolved_style(
                policy,
                style,
                first_line,
                max_width_px,
                font_size_px,
            )?;
            if measured.width_px <= max_width_px {
                let reusable = (measured.style_key == style.style_key).then_some(measured);
                return Ok((Some((trimmed.to_string(), reusable)), false));
            }
        }
        let shortened =
            self.ellipsize_text(policy, style, first_line, max_width_px, font_size_px)?;
        Ok((Some((shortened, None)), true))
    }

    fn ellipsize_text(
        &self,
        policy: &CaptionLayoutPolicy,
        style: &DirectWriteResolvedTextStyle,
        text: &str,
        max_width_px: f32,
        font_size_px: f32,
    ) -> Result<String, windows::core::Error> {
        let trimmed = trim_caption(text);
        let ellipsis = "...";
        let ellipsis_width = self
            .measure_centered_line_for_resolved_style(
                policy,
                style,
                ellipsis,
                max_width_px,
                font_size_px,
            )?
            .width_px;
        if ellipsis_width >= max_width_px {
            return Ok(ellipsis.to_string());
        }

        let mut best = String::new();
        let boundaries = trimmed
            .grapheme_indices(true)
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let mut low = 0usize;
        let mut high = boundaries.len();
        while low <= high {
            let mid = (low + high) / 2;
            let candidate = match boundaries.get(mid) {
                Some(index) => format!("{}{}", &trimmed[..*index], ellipsis),
                None => format!("{trimmed}{ellipsis}"),
            };
            let fits = self
                .measure_centered_line_for_resolved_style(
                    policy,
                    style,
                    &candidate,
                    max_width_px,
                    font_size_px,
                )?
                .width_px
                <= max_width_px;
            if fits {
                best = candidate;
                low = mid.saturating_add(1);
            } else if mid == 0 {
                break;
            } else {
                high = mid - 1;
            }
        }

        Ok(if best.is_empty() {
            ellipsis.to_string()
        } else {
            best
        })
    }

    fn longest_fitting_prefix<'a>(
        &self,
        policy: &CaptionLayoutPolicy,
        style: &DirectWriteResolvedTextStyle,
        text: &'a str,
        max_width_px: f32,
        font_size_px: f32,
    ) -> Result<(&'a str, Option<MeasuredLine>), windows::core::Error> {
        let trimmed = trim_caption_start(text);
        if trimmed.is_empty() {
            return Ok(("", None));
        }

        let full_measurement = self.measure_centered_line_for_resolved_style(
            policy,
            style,
            trimmed,
            max_width_px,
            font_size_px,
        )?;
        if full_measurement.width_px <= max_width_px {
            let reusable =
                (full_measurement.style_key == style.style_key).then_some(full_measurement);
            return Ok((trimmed, reusable));
        }
        let mut cacheable = full_measurement.style_key == style.style_key;
        if cacheable {
            let mut boundaries = self.wrapping_boundaries.borrow_mut();
            if let Some(index) = boundaries.iter().rposition(|entry| {
                entry.style_key == style.style_key
                    && entry.font_size_bits == font_size_px.to_bits()
                    && entry.width_bits == max_width_px.to_bits()
                    && trimmed.starts_with(&entry.tested_prefix)
            }) {
                let entry = boundaries.remove(index);
                let best_end = entry.best_end;
                boundaries.push(entry);
                return Ok((&trimmed[..best_end], None));
            }
        }

        let mut best_end = 0usize;
        let mut tested_end = 0usize;
        for (index, cluster) in trimmed.grapheme_indices(true) {
            let end = index + cluster.len();
            let candidate = trim_caption_end(&trimmed[..end]);
            if candidate.is_empty() {
                continue;
            }
            let measurement = self.measure_centered_line_for_resolved_style(
                policy,
                style,
                candidate,
                max_width_px,
                font_size_px,
            )?;
            cacheable &= measurement.style_key == style.style_key;
            if measurement.width_px <= max_width_px {
                best_end = candidate.len();
                continue;
            }
            tested_end = end;
            break;
        }
        if cacheable && best_end > 0 && tested_end > 0 && tested_end <= WRAPPING_BOUNDARY_BYTES {
            let mut boundaries = self.wrapping_boundaries.borrow_mut();
            if boundaries.len() == WRAPPING_BOUNDARY_CAP {
                boundaries.remove(0);
            }
            boundaries.push(WrappingBoundary {
                style_key: style.style_key,
                font_size_bits: font_size_px.to_bits(),
                width_bits: max_width_px.to_bits(),
                tested_prefix: trimmed[..tested_end].to_string(),
                best_end,
            });
        }

        Ok((&trimmed[..best_end], None))
    }

    fn measure_centered_line_for_resolved_style(
        &self,
        policy: &CaptionLayoutPolicy,
        resolved_style: &DirectWriteResolvedTextStyle,
        text: &str,
        content_width_px: f32,
        font_size_px: f32,
    ) -> Result<MeasuredLine, windows::core::Error> {
        let (text_layout, style) = self.create_text_layout_for_resolved_style(
            policy,
            resolved_style,
            text,
            font_size_px,
            content_width_px,
            font_size_px * 1.5,
            DWRITE_WORD_WRAPPING_NO_WRAP,
            None,
        )?;
        let mut metrics = DWRITE_TEXT_METRICS::default();
        unsafe {
            text_layout.GetMetrics(&mut metrics)?;
        }
        Ok(MeasuredLine {
            style_key: style.style_key,
            style,
            width_px: metrics.width,
            origin_x_px: metrics.left,
            layout: text_layout,
        })
    }

    fn create_text_layout_for_resolved_style(
        &self,
        _policy: &CaptionLayoutPolicy,
        resolved_style: &DirectWriteResolvedTextStyle,
        text: &str,
        font_size_px: f32,
        max_width_px: f32,
        max_height_px: f32,
        word_wrapping: windows::Win32::Graphics::DirectWrite::DWRITE_WORD_WRAPPING,
        trimming_sign: Option<&IDWriteInlineObject>,
    ) -> Result<(IDWriteTextLayout, TextStyleDescriptor), windows::core::Error> {
        let (text_format, style) = match self.create_text_format_for_resolved_style(
            resolved_style,
            font_size_px,
            word_wrapping,
            trimming_sign,
        ) {
            Ok(text_format) => (text_format, resolved_style.descriptor()),
            Err(_error) if !resolved_style.is_style_failure_fallback => {
                let fallback = FontResolver::style_resolution_failure_fallback_for_bucket_locale(
                    resolved_style.bucket,
                    resolved_style.locale.clone(),
                );
                let fallback_style =
                    DirectWriteResolvedTextStyle::from_style(fallback, DWRITE_FONT_WEIGHT_NORMAL);
                let text_format = self.create_text_format_for_resolved_style(
                    &fallback_style,
                    font_size_px,
                    word_wrapping,
                    trimming_sign,
                )?;
                (text_format, fallback_style.descriptor())
            }
            Err(error) => return Err(error),
        };
        let utf16: Vec<u16> = text.encode_utf16().collect();
        let text_layout = unsafe {
            self.factory
                .CreateTextLayout(&utf16, &text_format, max_width_px, max_height_px)?
        };
        if let Ok(text_layout_2) = text_layout.cast::<IDWriteTextLayout2>() {
            unsafe {
                text_layout_2.SetFontFallback(&self.font_fallback)?;
            }
        }
        Ok((text_layout, style))
    }

    fn create_text_format_for_resolved_style(
        &self,
        resolved_style: &DirectWriteResolvedTextStyle,
        font_size_px: f32,
        word_wrapping: windows::Win32::Graphics::DirectWrite::DWRITE_WORD_WRAPPING,
        trimming_sign: Option<&IDWriteInlineObject>,
    ) -> Result<IDWriteTextFormat, windows::core::Error> {
        if resolved_style.source == FontSource::BundledNotoMedium
            && self.bundled_font_collection.is_none()
        {
            let fallback = FontResolver::style_resolution_failure_fallback_for_bucket_locale(
                resolved_style.bucket,
                resolved_style.locale.clone(),
            );
            let fallback_style =
                DirectWriteResolvedTextStyle::from_style(fallback, DWRITE_FONT_WEIGHT_NORMAL);
            return self.create_text_format_for_resolved_style(
                &fallback_style,
                font_size_px,
                word_wrapping,
                trimming_sign,
            );
        }
        let key = (
            resolved_style.style_key,
            font_size_px.to_bits(),
            word_wrapping.0,
        );
        if trimming_sign.is_none() {
            if let Some(format) = self.measurement_formats.borrow_mut().get(&key) {
                return Ok(format.clone());
            }
        }
        let locale = utf16_null(&resolved_style.locale);
        let face_name = utf16_null(&resolved_style.family_name);
        let text_format = unsafe {
            self.factory.CreateTextFormat(
                PCWSTR::from_raw(face_name.as_ptr()),
                if resolved_style.source == FontSource::BundledNotoMedium {
                    self.bundled_font_collection
                        .as_ref()
                        .map(|collection| collection.collection())
                } else {
                    None
                },
                resolved_style.weight,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                font_size_px,
                PCWSTR::from_raw(locale.as_ptr()),
            )?
        };
        unsafe {
            text_format.SetWordWrapping(word_wrapping)?;
            text_format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER)?;
            if let Ok(text_format_1) = text_format.cast::<IDWriteTextFormat1>() {
                text_format_1.SetFontFallback(&self.font_fallback)?;
            }
            if let Some(trimming_sign) = trimming_sign {
                text_format.SetTrimming(
                    &DWRITE_TRIMMING {
                        granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
                        delimiter: 0,
                        delimiterCount: 0,
                    },
                    trimming_sign,
                )?;
            }
        }
        if trimming_sign.is_none() {
            self.measurement_formats
                .borrow_mut()
                .insert(key, text_format.clone());
        }
        Ok(text_format)
    }

    fn resolve_text_style(
        &self,
        policy: &CaptionLayoutPolicy,
        language: Option<&str>,
        text: &str,
    ) -> DirectWriteResolvedTextStyle {
        let requested_style = self.font_resolver.resolve(language, text);
        if requested_style.source == FontSource::BundledNotoMedium
            && self.bundled_font_collection.is_some()
        {
            return DirectWriteResolvedTextStyle::from_style(
                requested_style,
                DWRITE_FONT_WEIGHT_MEDIUM,
            );
        }
        for family_name in requested_style
            .system_fallback_families()
            .iter()
            .copied()
            .filter(|candidate| *candidate != "DirectWrite system fallback")
        {
            let family = match self.find_font_family(family_name) {
                Ok(Some(family)) => family,
                Ok(None) => continue,
                Err(_error) => {
                    break;
                }
            };
            let Some(weight) = (match resolve_family_weight(&family, policy) {
                Ok(weight) => weight,
                Err(_error) => {
                    break;
                }
            }) else {
                continue;
            };
            let style_key = TextStyleKey::from_parts(
                requested_style.bucket,
                FontSource::SystemFont,
                None,
                family_name,
                font_weight_from_dwrite_weight(weight),
                &requested_style.locale,
            );
            return DirectWriteResolvedTextStyle {
                family_name: family_name.to_string(),
                weight,
                locale: requested_style.locale,
                source: FontSource::SystemFont,
                bucket: requested_style.bucket,
                style_key,
                is_style_failure_fallback: false,
            };
        }
        let fallback = FontResolver::style_resolution_failure_fallback_for_style(&requested_style);
        DirectWriteResolvedTextStyle::from_style(fallback, DWRITE_FONT_WEIGHT_NORMAL)
    }

    fn find_font_family(
        &self,
        family_name: &str,
    ) -> Result<Option<IDWriteFontFamily>, windows::core::Error> {
        let family_name = utf16_null(family_name);
        let mut index = 0;
        let mut exists = false.into();
        unsafe {
            self.system_font_collection.FindFamilyName(
                PCWSTR::from_raw(family_name.as_ptr()),
                &mut index,
                &mut exists,
            )?;
            if !exists.as_bool() {
                return Ok(None);
            }
            self.system_font_collection.GetFontFamily(index).map(Some)
        }
    }
}

pub(crate) fn resolved_layout_has_drawable_text(layout: &ResolvedFrameLayout) -> bool {
    layout.speaker_divider.is_some()
        || layout.visible_blocks.iter().any(|block| {
            block
                .primary_lines
                .iter()
                .any(|line| !line.text.trim().is_empty())
                || block
                    .secondary_line
                    .as_ref()
                    .is_some_and(|line| !line.text.trim().is_empty())
        })
}

fn layout_cache_key_for_block(
    block: &CaptionBlock,
    content_width_px: f32,
    text_scale: f32,
    primary_style_key: TextStyleKey,
    secondary_style_key: TextStyleKey,
    fit_scales: CaptionFitScales,
) -> LayoutCacheKey {
    LayoutCacheKey {
        primary_text: block.primary_text.clone(),
        secondary_text: block.secondary_text.clone(),
        readings: block.readings.clone(),
        primary_style_key,
        secondary_style_key,
        channel: block.channel,
        speaker_style: block.speaker_style,
        block_variant: block.block_variant,
        secondary_enabled: block.secondary_enabled,
        secondary_reserved: block_reserves_secondary_row(block),
        primary_font_size_key: scalar_key(DEFAULT_FONT_SIZE_PX * text_scale * fit_scales.primary),
        secondary_font_size_key: scalar_key(
            DEFAULT_FONT_SIZE_PX * text_scale * SECONDARY_FONT_SCALE * fit_scales.secondary,
        ),
        content_width_key: content_width_px.round() as u32,
        text_scale_key: scalar_key(text_scale),
    }
}

fn style_descriptor_for_text(
    resolver: &FontResolver,
    language: Option<&str>,
    text: &str,
) -> TextStyleDescriptor {
    let style = resolver.resolve(language, text);
    let style_key = style.style_key();
    TextStyleDescriptor::from_parts(
        style.family_name,
        style.weight,
        style.locale,
        style.source,
        style.bucket,
        style_key,
    )
}

fn block_reserves_secondary_row(block: &CaptionBlock) -> bool {
    block.secondary_enabled
        || (!block.readings.primary_visible(&block.primary_text)
            && (block.slot_assigned
                || matches!(block.block_variant, CaptionBlockVariant::ActivePeer)))
}

fn materialize_resolved_block_layout(
    block: &CaptionBlock,
    layout_cache_key: LayoutCacheKey,
    template: &CachedBlockLayoutTemplate,
    strip_left_px: f32,
    stable_top_px: f32,
) -> ResolvedBlockLayout {
    let render_top_px = stable_top_px + block.offset_y_px;
    let bounds = template
        .bounds
        .translate(strip_left_px, render_top_px)
        .scale_y_from_top(block.height_scale);
    let primary_lines = template
        .primary_lines
        .iter()
        .map(|line| {
            materialize_resolved_line_layout(line, strip_left_px, render_top_px, block.height_scale)
        })
        .collect::<Vec<_>>();
    let secondary_line = template.secondary_line.as_ref().map(|line| {
        materialize_resolved_line_layout(line, strip_left_px, render_top_px, block.height_scale)
    });
    let visual_bounds = template
        .visual_bounds
        .translate(strip_left_px, render_top_px)
        .scale_y_from_top(render_top_px, block.height_scale);
    let main_offset_y_px = if block.main_slide_remaining != 0.0 {
        primary_lines
            .iter()
            .find(|line| !line.text.trim().is_empty())
            .or(secondary_line.as_ref())
            .map_or(0.0, |line| {
                block.main_slide_remaining * MAIN_SLIDE_FONT_FRACTION * line.font_size_px
            })
    } else {
        0.0
    };

    ResolvedBlockLayout {
        id: block.id.clone(),
        layout_cache_key,
        channel: block.channel,
        speaker_style: block.speaker_style,
        block_variant: block.block_variant,
        primary_lines,
        secondary_line,
        reading_lines: template
            .reading_lines
            .iter()
            .map(|line| {
                materialize_resolved_line_layout(
                    line,
                    strip_left_px,
                    render_top_px,
                    block.height_scale,
                )
            })
            .collect(),
        secondary_reserved: template.secondary_reserved,
        bounds,
        visual_bounds,
        content_width_px: template.content_width_px,
        opacity: block.opacity,
        render_offset_y_px: block.offset_y_px,
        render_height_scale: block.height_scale,
        main_offset_y_px,
        truncated_primary: template.truncated_primary,
        truncated_secondary: template.truncated_secondary,
    }
}

fn materialize_resolved_line_layout(
    line: &CachedLineLayoutTemplate,
    strip_left_px: f32,
    render_top_px: f32,
    render_height_scale: f32,
) -> ResolvedLineLayout {
    ResolvedLineLayout {
        retained: line.retained.clone(),
        local_origin: (line.origin_x, line.origin_y),
        text: line.text.clone(),
        role: line.role,
        style_key: line.style_key,
        style: line.style.clone(),
        width_px: line.width_px,
        origin_x: strip_left_px + line.origin_x,
        origin_y: render_top_px + line.origin_y * render_height_scale,
        font_size_px: line.font_size_px,
        visual_bounds: line
            .visual_bounds
            .translate(strip_left_px, render_top_px)
            .scale_y_from_top(render_top_px, render_height_scale),
    }
}

fn trim_caption_start(text: &str) -> &str {
    if !text.starts_with(char::is_whitespace) {
        return text;
    }
    let offset = text
        .grapheme_indices(true)
        .find(|(_, cluster)| !cluster.chars().all(char::is_whitespace))
        .map_or(text.len(), |(offset, _)| offset);
    &text[offset..]
}

fn trim_caption_end(text: &str) -> &str {
    if !text.ends_with(char::is_whitespace) {
        return text;
    }
    let end = text
        .grapheme_indices(true)
        .rfind(|(_, cluster)| !cluster.chars().all(char::is_whitespace))
        .map_or(0, |(offset, cluster)| offset + cluster.len());
    &text[..end]
}

fn trim_caption(text: &str) -> &str {
    trim_caption_start(trim_caption_end(text))
}

fn scalar_key(value: f32) -> u32 {
    (value * 100.0).round() as u32
}

fn line_visual_bounds(
    origin_x: f32,
    origin_y: f32,
    width_px: f32,
    font_size_px: f32,
) -> VisualBounds {
    VisualBounds::new(
        origin_x - TEXT_OUTLINE_OVERHANG_PX,
        origin_y - TEXT_OUTLINE_OVERHANG_PX,
        origin_x + width_px + TEXT_OUTLINE_OVERHANG_PX,
        origin_y + ordinary_paint_height(font_size_px) + TEXT_OUTLINE_OVERHANG_PX,
    )
}

fn block_visual_bounds_from_templates(
    bounds: BlockBounds,
    primary_lines: &[CachedLineLayoutTemplate],
    secondary_line: Option<&CachedLineLayoutTemplate>,
    reading_lines: &[CachedLineLayoutTemplate],
) -> VisualBounds {
    let mut left_px = bounds.left_px - TEXT_OUTLINE_OVERHANG_PX;
    let mut top_px = bounds.top_px - TEXT_OUTLINE_OVERHANG_PX;
    let mut right_px = bounds.right_px + TEXT_OUTLINE_OVERHANG_PX;
    let mut bottom_px = bounds.bottom_px + TEXT_OUTLINE_OVERHANG_PX;

    for line in primary_lines
        .iter()
        .chain(secondary_line.iter().copied())
        .chain(reading_lines)
        .filter(|line| !line.text.trim().is_empty())
    {
        left_px = left_px.min(line.visual_bounds.left_px);
        top_px = top_px.min(line.visual_bounds.top_px);
        right_px = right_px.max(line.visual_bounds.right_px);
        bottom_px = bottom_px.max(line.visual_bounds.bottom_px);
    }

    VisualBounds::new(left_px, top_px, right_px, bottom_px)
}

fn wrap_text(text: &str, max_width_px: f32, average_glyph_advance_px: f32) -> Vec<String> {
    let mut lines = Vec::new();

    for paragraph in text.lines() {
        let mut remaining = trim_caption_start(paragraph);
        if remaining.is_empty() {
            lines.push(String::new());
            continue;
        }

        let mut current = String::new();
        while !remaining.is_empty() {
            let end = remaining
                .grapheme_indices(true)
                .find(|(_, cluster)| cluster.chars().all(char::is_whitespace))
                .map_or(remaining.len(), |(index, _)| index);
            let word = &remaining[..end];
            remaining = trim_caption_start(&remaining[end..]);
            if current.is_empty() {
                push_word_chunks(
                    &mut lines,
                    &mut current,
                    word,
                    max_width_px,
                    average_glyph_advance_px,
                );
                continue;
            }

            let candidate = format!("{current} {word}");
            if measure_text_width(&candidate, average_glyph_advance_px) <= max_width_px {
                current.push(' ');
                current.push_str(word);
                continue;
            }

            lines.push(std::mem::take(&mut current));
            push_word_chunks(
                &mut lines,
                &mut current,
                word,
                max_width_px,
                average_glyph_advance_px,
            );
        }

        if !current.is_empty() {
            lines.push(current);
        }
    }

    if lines.is_empty() {
        lines.push(String::new());
    }

    lines
}

fn ellipsize_text(
    text: &str,
    max_width_px: f32,
    average_glyph_advance_px: f32,
) -> (Option<String>, bool) {
    let trimmed = trim_caption(text);
    if trimmed.is_empty() {
        return (None, false);
    }
    let first_line = trimmed.lines().next().unwrap_or("");
    if first_line.len() == trimmed.len()
        && measure_text_width(first_line, average_glyph_advance_px) <= max_width_px
    {
        return (Some(trimmed.to_string()), false);
    }

    let ellipsis = "...";
    let ellipsis_width = measure_text_width(ellipsis, average_glyph_advance_px);
    if ellipsis_width >= max_width_px {
        return (Some(ellipsis.to_string()), true);
    }

    let mut width = ellipsis_width;
    let mut end = 0;
    for cluster in first_line.graphemes(true) {
        width += measure_text_width(cluster, average_glyph_advance_px);
        if width > max_width_px {
            break;
        }
        end += cluster.len();
    }
    (Some(format!("{}{ellipsis}", &first_line[..end])), true)
}

fn push_word_chunks(
    lines: &mut Vec<String>,
    current: &mut String,
    word: &str,
    max_width_px: f32,
    average_glyph_advance_px: f32,
) {
    if measure_text_width(word, average_glyph_advance_px) <= max_width_px {
        current.push_str(word);
        return;
    }

    let mut start = 0;
    let mut width = 0.0;
    for (index, cluster) in word.grapheme_indices(true) {
        let cluster_width = measure_text_width(cluster, average_glyph_advance_px);
        if start < index && width + cluster_width > max_width_px {
            lines.push(word[start..index].to_string());
            start = index;
            width = 0.0;
        }
        width += cluster_width;
    }
    current.push_str(&word[start..]);
}

fn measure_text_width(text: &str, average_glyph_advance_px: f32) -> f32 {
    text.chars()
        .map(|ch| match ch {
            ' ' => average_glyph_advance_px * 0.45,
            '0'..='9' | 'A'..='Z' => average_glyph_advance_px * 0.68,
            'a'..='z' => average_glyph_advance_px * 0.62,
            '.' | ',' | ':' | ';' | '\'' | '"' | '!' | '?' | '(' | ')' | '[' | ']' | '{' | '}'
            | '-' | '_' | '/' => average_glyph_advance_px * 0.55,
            _ if matches!(
                ch as u32,
                0x3040..=0x30ff
                    | 0x3400..=0x4dbf
                    | 0x4e00..=0x9fff
                    | 0xac00..=0xd7af
                    | 0xf900..=0xfaff
            ) =>
            {
                average_glyph_advance_px
            }
            _ => average_glyph_advance_px * 0.72,
        })
        .sum()
}

fn caption_fit_scale(
    text: &str,
    width_px: f32,
    line_budget: usize,
    average_glyph_advance_px: f32,
) -> f32 {
    let levels = [1.0, 0.9, 0.8];
    let mut estimated_widths = [0.0; 3];
    for paragraph in text.trim().lines() {
        let estimated_width = measure_text_width(paragraph, average_glyph_advance_px);
        for (estimate, scale) in estimated_widths.iter_mut().zip(levels) {
            *estimate += (estimated_width * scale).max(width_px);
        }
    }
    let capacity_px = width_px * line_budget as f32 * 1.10;
    levels
        .into_iter()
        .zip(estimated_widths)
        .find_map(|(scale, estimate)| (estimate <= capacity_px).then_some(scale))
        .unwrap_or(0.8)
}

#[cfg(windows)]
fn resolve_family_weight(
    family: &IDWriteFontFamily,
    policy: &CaptionLayoutPolicy,
) -> Result<Option<windows::Win32::Graphics::DirectWrite::DWRITE_FONT_WEIGHT>, windows::core::Error>
{
    for weight in preferred_weight_chain(policy) {
        let font = unsafe {
            family.GetFirstMatchingFont(
                weight,
                DWRITE_FONT_STRETCH_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
            )?
        };
        if unsafe { font.GetWeight() } == weight {
            return Ok(Some(weight));
        }
    }
    Ok(None)
}

#[cfg(windows)]
fn preferred_weight_chain(
    policy: &CaptionLayoutPolicy,
) -> Vec<windows::Win32::Graphics::DirectWrite::DWRITE_FONT_WEIGHT> {
    policy
        .preferred_weights()
        .into_iter()
        .map(|weight| match weight {
            "Semibold" => DWRITE_FONT_WEIGHT_SEMI_BOLD,
            "Medium" => DWRITE_FONT_WEIGHT_MEDIUM,
            _ => DWRITE_FONT_WEIGHT_NORMAL,
        })
        .collect()
}

#[cfg(windows)]
fn font_weight_from_dwrite_weight(weight: DWRITE_FONT_WEIGHT) -> FontWeight {
    if weight == DWRITE_FONT_WEIGHT_SEMI_BOLD {
        FontWeight::SemiBold
    } else if weight == DWRITE_FONT_WEIGHT_MEDIUM {
        FontWeight::Medium
    } else {
        FontWeight::Regular
    }
}

#[cfg(windows)]
fn utf16_null(value: &str) -> Vec<u16> {
    value.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(test)]
mod tests {
    use super::super::types::{
        effective_background_alpha, fill_color_for_channel, outline_offsets_px,
        TEXT_OUTLINE_OVERHANG_PX,
    };
    use super::{measure_text_width, wrap_text, CaptionLayoutPolicy};
    use crate::renderer::{
        CaptionBlock, CaptionChannel, CaptionPresentation, FontResolver, SpeakerStyle,
    };

    fn fallback_styles(
        block: &CaptionBlock,
    ) -> (super::TextStyleDescriptor, super::TextStyleDescriptor) {
        let resolver = FontResolver::default();
        (
            super::style_descriptor_for_text(
                &resolver,
                block.primary_language.as_deref(),
                &block.primary_text,
            ),
            super::style_descriptor_for_text(
                &resolver,
                block.secondary_language.as_deref(),
                &block.secondary_text,
            ),
        )
    }

    #[test]
    fn wrap_text_splits_long_words_into_measured_chunks() {
        let lines = wrap_text("abcdefgh", 160.0, 80.0);
        assert_eq!(lines, vec!["abc", "def", "gh"]);
    }

    #[test]
    fn fallback_wrap_keeps_whitespace_marks_jamo_and_emoji_together() {
        assert_eq!(
            wrap_text("  \u{301}한👩‍💻", 50.0, 80.0),
            vec![" \u{301}", "한", "👩‍💻"]
        );
    }

    #[test]
    fn measure_text_width_treats_cjk_as_wider_than_latin() {
        assert!(measure_text_width("안녕", 80.0) > measure_text_width("hi", 80.0));
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 0.01,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn fallback_layout_uses_scaled_average_glyph_advance_for_132px_primary() {
        let policy = CaptionLayoutPolicy::default();
        let block = CaptionBlock::new("fallback", "aaaaaaaaaaaaaaa");
        let (primary_style, secondary_style) = fallback_styles(&block);
        let template = policy.build_fallback_block_template(
            &block,
            699.0,
            1.0,
            primary_style,
            secondary_style,
        );

        let primary_texts = template
            .primary_lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>();

        assert_eq!(primary_texts, vec!["aaaaaaaaaaaaaaa"]);
        assert_close(template.primary_lines[0].font_size_px, 132.0);
    }

    #[cfg(windows)]
    #[test]
    fn windows_graphics_wrapped_mixed_script_layout_cache_key_is_reachable_on_second_resolve() {
        let policy = CaptionLayoutPolicy::default();
        let engine = super::DirectWriteLayoutEngine::new_for_test()
            .expect("DirectWrite layout should initialize on Windows");
        let presentation = CaptionPresentation::default();
        let block = CaptionBlock::new(
            "mixed",
            format!(
                "{} 日本語",
                "streaming translation captions should keep the newest utterance readable "
                    .repeat(4)
            ),
        );
        let mut cache = super::LayoutCache::with_capacity(4);
        let mut diagnostics = super::RenderDiagnostics::default();

        let first = policy
            .resolve_blocks_for_presentation_windows_cached(
                std::slice::from_ref(&block),
                1100,
                900,
                &presentation,
                &engine,
                Some((&mut cache, &mut diagnostics)),
            )
            .expect("DirectWrite layout should initialize on Windows");
        assert!(
            first.visible_blocks[0].primary_lines.len() > 1,
            "test text must wrap so lookup and measured-line style can diverge"
        );

        let lookup_key = &first.visible_blocks[0].layout_cache_key;
        assert!(
            cache.get(lookup_key).is_some(),
            "first resolve should insert using the same key the second resolve will look up"
        );
        assert_eq!(diagnostics.layout_cache_misses, 1);
        assert_eq!(diagnostics.layout_cache_hits, 0);
        diagnostics = super::RenderDiagnostics::default();

        let second = policy
            .resolve_blocks_for_presentation_windows_cached(
                &[block],
                1100,
                900,
                &presentation,
                &engine,
                Some((&mut cache, &mut diagnostics)),
            )
            .expect("DirectWrite layout should initialize on Windows");

        assert_eq!(cache.len(), 1);
        assert_eq!(diagnostics.layout_cache_hits, 1);
        assert_eq!(diagnostics.layout_cache_misses, 0);
        assert_eq!(first, second);
    }

    #[test]
    fn fill_color_for_channel_uses_fixed_text_only_palette() {
        let expected = [
            ("gold", 0xFFD700u32),
            ("cyan", 0x40DBFF),
            ("coral", 0xFF7F5C),
            ("blue", 0x7593FF),
        ];
        for (token, rgb) in expected {
            let style = SpeakerStyle::from_token(Some(token));
            let color = fill_color_for_channel(CaptionChannel::PeerChannel, style);
            assert_eq!(
                color,
                (
                    ((rgb >> 16) & 255) as f32 / 255.0,
                    ((rgb >> 8) & 255) as f32 / 255.0,
                    (rgb & 255) as f32 / 255.0,
                    1.0,
                ),
                "{token}"
            );
            assert_eq!(
                fill_color_for_channel(CaptionChannel::SelfChannel, style),
                (1.0, 1.0, 1.0, 1.0)
            );
        }
        for token in [
            None,
            Some("gray"),
            Some("p02"),
            Some("p14"),
            Some("GOLD"),
            Some(""),
        ] {
            assert_eq!(
                fill_color_for_channel(
                    CaptionChannel::PeerChannel,
                    SpeakerStyle::from_token(token)
                ),
                (180.0 / 255.0, 180.0 / 255.0, 180.0 / 255.0, 1.0),
            );
        }
    }

    #[test]
    fn outline_offsets_px_match_the_vr_outline_profile() {
        let offsets = outline_offsets_px();
        assert_eq!(offsets.len(), 4);
        assert_eq!(offsets[0].1, 0.0);
        assert_eq!(offsets[1].1, 0.0);
        assert_eq!(offsets[2].0, 0.0);
        assert_eq!(offsets[3].0, 0.0);
        assert_eq!(offsets[0].0, -offsets[1].0);
        assert_eq!(offsets[2].1, -offsets[3].1);
        assert!(offsets[0].0.abs() > 0.0);
        assert!(offsets[2].1.abs() > 0.0);
        assert_eq!(
            offsets[0].0.abs().max(offsets[2].1.abs()),
            TEXT_OUTLINE_OVERHANG_PX
        );
    }

    #[test]
    fn effective_background_alpha_is_zero_for_text_only_overlay() {
        let presentation = CaptionPresentation {
            background_alpha: 0.82,
            text_scale: 1.0,
            speaker_divider: false,
        };

        assert_eq!(effective_background_alpha(true, &presentation), 0.0);
        assert_eq!(effective_background_alpha(false, &presentation), 0.0);
    }
}
