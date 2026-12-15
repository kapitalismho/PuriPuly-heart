use std::collections::HashMap;
use std::path::Path;

use windows::core::{Interface, PCWSTR};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteFactory2, IDWriteFontCollection,
    IDWriteFontFallback, IDWriteTextFormat, IDWriteTextFormat1, IDWriteTextLayout,
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT, DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_TEXT_METRICS,
    DWRITE_WORD_WRAPPING_NO_WRAP,
};

use super::processing::{PreparedRegion, Rect, WorkingPhoto};
use super::state::{FontHint, LayoutHint};
use crate::renderer::{
    load_bundled_fonts, runtime_bundled_font_dirs, system_ui_language_hint, BundledFaceSet,
    FontResolver, FontSource, ResolvedFontStyle, TextStyleKey, WindowsBundledFontCollection,
};
use fonts::Face;

mod fit;
mod flow;
mod fonts;
mod layout;
mod measurement;
mod space;
mod tone;

const METRIC_EM: f32 = 200.0;
const LAYOUT_LIMIT: f32 = 32768.0;
const FLOOR_RATIO: f32 = 0.0100;
const HARD_FLOOR_RATIO: f32 = 0.0084;

pub use measurement::{measure_source, SourceMeasurement};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Horizontal,
    Vertical,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutKind {
    Lines,
    Horizontal,
    Vertical,
}

#[derive(Clone, Debug)]
pub struct PositionedTextRun {
    pub layout: IDWriteTextLayout,
    pub text: String,
    pub size: f32,
    pub origin: [f32; 2],
    pub ink: Rect,
}

#[derive(Clone, Debug)]
pub struct OutlineStyle {
    pub color: [u8; 3],
    pub width: f32,
}

#[derive(Clone, Debug)]
pub struct TextStyle {
    pub fill: [u8; 3],
    pub outline: Option<OutlineStyle>,
}

#[derive(Clone, Debug)]
pub struct TypesetBlock {
    pub font: FontMetrics,
    pub runs: Vec<PositionedTextRun>,
    pub collision_boxes: Vec<Rect>,
    pub angle_degrees: f32,
    pub center: [f32; 2],
    pub style: TextStyle,
    pub selected_size: f32,
    pub source_cap: f32,
    pub floor: f32,
    pub hard_floor: f32,
    pub collision: bool,
    pub overlap_area: f32,
    pub region_overflow: bool,
    pub kind: LayoutKind,
    pub source_vertical: bool,
}

#[derive(Clone, Debug)]
pub struct FontMetrics {
    pub family: String,
    pub source: String,
    pub weight: i32,
    pub ink_ratio: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct TextMetrics {
    pub advance: f32,
    pub ink: Rect,
}

struct RowGuide {
    face: Option<Face>,
    extent: Rect,
    glyph: f32,
    size: f32,
    hint: LayoutHint,
    fill: [u8; 3],
}

impl RowGuide {
    fn new(region: &PreparedRegion, info: &SourceMeasurement, hint: LayoutHint) -> Option<Self> {
        ((region.source_lines == 1
            || (matches!(
                hint,
                LayoutHint::Left | LayoutHint::Right | LayoutHint::Item | LayoutHint::Center
            ) && info.slots.len() >= 2))
            && info.direction == Direction::Horizontal
            && info.angle_degrees.abs() <= 4.0
            && info.extent.width() >= info.glyph_size * 4.0
            && !matches!(
                hint,
                LayoutHint::Strip | LayoutHint::Heading | LayoutHint::Bubble
            ))
        .then_some(Self {
            face: None,
            extent: info.extent,
            glyph: info.glyph_size,
            size: 0.0,
            hint,
            fill: region.fill,
        })
    }

    fn follows(&self, prior: &Self) -> bool {
        let gap = self.extent.top - prior.extent.bottom;
        if self.hint != prior.hint
            || (self.glyph - prior.glyph).abs() > prior.glyph * 0.2
            || gap < -0.2 * self.glyph
            || gap > 2.0 * self.glyph
            || (0..3).any(|i| self.fill[i].abs_diff(prior.fill[i]) > 26)
        {
            return false;
        }
        let left = self.extent.left - prior.extent.left;
        let right = self.extent.right - prior.extent.right;
        left.abs().min(right.abs()).min((left + right).abs() * 0.5) < self.glyph * 0.45
    }
}

pub struct PhotoTypesetter {
    row: Option<RowGuide>,
    metrics: DirectWriteMetrics,
    placed: Vec<Rect>,
    language: Option<String>,
}

impl PhotoTypesetter {
    pub fn new() -> Result<Self, String> {
        let dirs = runtime_bundled_font_dirs()
            .map(Vec::from)
            .map_err(|error| format!("resolve photo bundled font directory: {error}"));
        Self::create(dirs, false)
    }

    pub fn with_font_dir(dir: &Path) -> Result<Self, String> {
        Self::create(Ok(vec![dir.to_path_buf()]), true)
    }

    fn create(
        dirs: Result<Vec<std::path::PathBuf>, String>,
        required: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            metrics: DirectWriteMetrics::new(dirs, required)?,
            placed: Vec::new(),
            row: None,
            language: None,
        })
    }

    pub fn set_language(&mut self, language: Option<&str>) {
        if self.language.as_deref() != language {
            self.row = None;
            self.language = language.map(str::to_owned);
        }
    }

    pub fn reset(&mut self) {
        self.placed.clear();
        self.row = None;
        self.metrics.extras.clear();
        self.metrics.style_key = None;
        self.metrics.active_collection = None;
        self.metrics.cache.clear();
        self.metrics.formats.clear();
        self.metrics.layouts.clear();
    }

    pub fn font_metrics(&self) -> &FontMetrics {
        &self.metrics.font_metrics
    }

    pub fn measure_text(&mut self, text: &str, size: f32) -> Result<TextMetrics, String> {
        self.metrics.measure(text, size)
    }

    pub fn placed_boxes(&self) -> &[Rect] {
        &self.placed
    }

    pub fn typeset(
        &mut self,
        photo: &WorkingPhoto,
        region: &PreparedRegion,
        translation: &str,
    ) -> Result<TypesetBlock, String> {
        self.typeset_with_hint(
            photo,
            region,
            translation,
            LayoutHint::Auto,
            FontHint::Legacy,
            &[],
        )
    }

    pub fn typeset_with_hint(
        &mut self,
        photo: &WorkingPhoto,
        region: &PreparedRegion,
        translation: &str,
        hint: LayoutHint,
        font: FontHint,
        preserved: &[Rect],
    ) -> Result<TypesetBlock, String> {
        self.metrics.cache.clear();
        self.metrics.formats.clear();
        self.metrics.layouts.clear();
        let height = photo.pixels.height() as f32;
        let long = photo.pixels.width().max(photo.pixels.height()) as f32;
        let floor = FLOOR_RATIO * long;
        let hard_floor = (HARD_FLOOR_RATIO * long).min(floor);
        let (hint, heading_edge) = match hint {
            LayoutHint::HeadingLeft => (LayoutHint::Heading, Some(layout::Alignment::Left)),
            LayoutHint::HeadingRight => (LayoutHint::Heading, Some(layout::Alignment::Right)),
            _ => (hint, None),
        };
        let mut info = SourceMeasurement::for_region(photo, region, hint);
        let text = translation.trim();
        let row = RowGuide::new(region, &info, hint);
        let prior = row
            .as_ref()
            .zip(self.row.as_ref())
            .filter(|(current, previous)| current.follows(previous))
            .and_then(|(_, previous)| previous.face);
        let face = fonts::choose(font, hint, &info, region, prior);
        self.metrics
            .select(self.language.as_deref(), text, face, info.direction)?;
        let cap = info.glyph_size / self.metrics.font_metrics.ink_ratio;
        if text.is_empty() {
            return Ok(TypesetBlock {
                font: self.metrics.font_metrics.clone(),
                runs: Vec::new(),
                collision_boxes: Vec::new(),
                angle_degrees: info.angle_degrees,
                center: info.center,
                style: tone::style(photo, region, &[], floor),
                selected_size: 0.0,
                source_cap: cap,
                floor,
                hard_floor,
                collision: false,
                overlap_area: 0.0,
                region_overflow: false,
                kind: LayoutKind::Horizontal,
                source_vertical: info.direction == Direction::Vertical,
            });
        }
        let mut model_box = region.bbox;
        if hint == LayoutHint::Bubble {
            if let Some(bounds) = info.bubble_bounds() {
                model_box = bounds;
                info.extent = bounds;
                info.slots.clear();
            }
            if let Some(inside) = info.paper_bounds(photo, region) {
                model_box = inside;
                info.extent = inside;
                info.slots.clear();
            }
        }
        let source_vertical = info.direction == Direction::Vertical;
        let upright = info.clone();
        let cap = info.orient(region, text, hint, &self.metrics.locale, long, cap);
        let mut limit = cap;
        let mut hint = hint;
        if region.source_lines == 1 && flow::marker(text, hint) == 0 {
            if let Some(expanded) = info.clear_space(photo, hint) {
                if expanded.width() > info.extent.width() {
                    hint = LayoutHint::Center;
                    limit = limit.min(info.glyph_size * 0.78);
                }
                info.extent = expanded;
                info.slots.clear();
                model_box = expanded;
            }
        }
        if matches!(
            hint,
            LayoutHint::Item | LayoutHint::Center | LayoutHint::Auto
        ) && region.source_lines == 1
            && info.angle_degrees == 0.0
            && info.slots.len() <= 1
            && (2..=6).contains(&text.chars().count())
            && text.chars().all(|c| c.is_alphanumeric())
        {
            let b = upright.extent;
            let h = b.height();
            if h > 1.55 * floor && b.width() > h * 0.68 && b.width() < 1.68 * h {
                let span = photo.quiet_wings(b, 2.0 * h, h);
                let advance = self.metrics.measure(text, 1.0)?.advance;
                if span > 0.80 * h
                    && advance * cap > 1.2 * b.width()
                    && advance * cap < 1.30 * (b.width() + 2.0 * span)
                {
                    info.direction = Direction::Horizontal;
                    info.extent = rect(b.left - span, b.top, b.right + span, b.bottom);
                    info.slots.clear();
                    model_box = info.extent;
                    hint = LayoutHint::Center;
                    limit = limit.min(0.92 * model_box.width() / advance);
                }
            }
        }
        if let (Some(current), Some(prior)) = (&row, &self.row) {
            if current.follows(prior) && prior.size >= floor {
                limit = limit.min(prior.size.max(0.52 * cap));
                if hint == LayoutHint::Auto
                    && (current.extent.left - prior.extent.left).abs() < info.glyph_size * 0.45
                    && (current.extent.right - prior.extent.right).abs() > info.glyph_size
                {
                    hint = LayoutHint::Left;
                }
            }
        }
        let flow = flow::Flow::new(&mut self.metrics, text, hint)?;
        let mut unrolled = false;
        if hint == LayoutHint::Strip
            && source_vertical
            && upright.angle_degrees == 0.0
            && info.angle_degrees == 90.0
            && !flow.stackable
            && flow.text.split_whitespace().count() >= 2
        {
            let b = upright.extent;
            let wings = photo.quiet_wings(b, 2.5 * b.width(), b.width());
            if wings > b.width() * 0.55 && photo.bordered_strip(b) {
                let space = rect(b.left - wings, b.top, b.right + wings, b.bottom);
                let single = 0.97 * info.extent.width()
                    / self.metrics.measure(&flow.text, 1.0)?.advance.max(0.01);
                let generous = space.width() >= space.height() * 0.38 && wings > 1.5 * b.width();
                let target = if generous {
                    (0.70 * cap.min(single)).max(0.55 * cap).max(floor)
                } else {
                    (0.93 * cap.min(single)).max(0.72 * cap).max(floor)
                };
                let fits = flow
                    .wrap((space.width() * 0.90) / target, false)
                    .is_some_and(|lines| {
                        lines.len() <= 6
                            && lines.len() as f32 * target * 1.34 <= space.height() * 0.91
                            && lines.iter().all(|x| x.chars().count() > 1)
                    });
                if fits && space.width() >= space.height() * 0.26 && cap >= floor {
                    info = upright.clone();
                    info.direction = Direction::Horizontal;
                    info.extent = space;
                    info.slots.clear();
                    model_box = space;
                    unrolled = true;
                } else if single < 0.78 * cap && flow.text.split_whitespace().count() >= 3 {
                    let h = wings.min(0.79 * b.width());
                    info.extent.top -= h;
                    info.extent.bottom += h;
                    model_box = info.extent;
                    unrolled = true;
                }
            }
        }
        if source_vertical
            && !unrolled
            && info.direction == Direction::Horizontal
            && info.angle_degrees.abs() > 55.0
            && info.extent.width() > 3.2 * info.extent.height()
        {
            let single = 0.97 * info.extent.width()
                / self.metrics.measure(&flow.text, 1.0)?.advance.max(0.01);
            let minimum = if region.source_lines > 1 && flow.lines.len() > 1 {
                0.60 * cap
            } else {
                0.35 * cap
            };
            if single >= floor.max(minimum) {
                limit = limit.min(single);
            }
        }
        if flow.indent == 0.0 && info.continuous_panel(photo, region, hint) {
            info.slots.clear();
            model_box = info.extent;
        }
        let obstacles;
        let placed = if preserved.is_empty() {
            self.placed.as_slice()
        } else {
            obstacles = self
                .placed
                .iter()
                .chain(preserved)
                .copied()
                .collect::<Vec<_>>();
            &obstacles
        };
        let frame = fit::Frame {
            info: &info,
            model_box,
            floor,
            hard_floor,
            cap: limit,
            placed,
            photo_bounds: rect(0.0, 0.0, photo.pixels.width() as f32, height),
        };
        let mut choice = Placement::resolve(&mut self.metrics, photo, region, frame, &flow)?;
        if let Some((wider, single)) =
            choice.wider_title(&mut self.metrics, photo, region, frame, &flow, &upright)?
        {
            info = wider;
            choice = single;
        } else if let Some(edge) = heading_edge {
            if region.source_lines == 1 && flow.lines.len() == 1 && !choice.collision {
                let size = choice.best.size;
                choice.align_heading(
                    edge,
                    fit::Frame {
                        info: &upright,
                        model_box: region.bbox,
                        ..frame
                    },
                    |ink| tone::style(photo, region, &[ink], size),
                );
            }
        }
        let Placement {
            best,
            style,
            collision_boxes,
            collision,
            overlap_area,
        } = choice;
        let mut runs = Vec::with_capacity(best.runs.len());
        for run in &best.runs {
            runs.push(PositionedTextRun {
                layout: self.metrics.create_layout(&run.text, run.size)?,
                text: run.text.clone(),
                size: run.size,
                origin: run.origin,
                ink: run.ink,
            });
        }
        self.row = row.filter(|_| !collision).map(|guide| RowGuide {
            face: (font != FontHint::Legacy && region.erase.is_some()).then_some(face),
            size: best.size,
            ..guide
        });
        self.placed.extend_from_slice(&collision_boxes);
        Ok(TypesetBlock {
            font: self.metrics.font_metrics.clone(),
            runs,
            collision_boxes,
            angle_degrees: info.angle_degrees,
            center: info.center,
            style,
            selected_size: best.size,
            source_cap: cap,
            floor,
            hard_floor,
            collision,
            overlap_area,
            region_overflow: best.overflow,
            kind: best.kind,
            source_vertical,
        })
    }
}

impl SourceMeasurement {
    fn orient(
        &mut self,
        region: &PreparedRegion,
        text: &str,
        hint: LayoutHint,
        locale: &str,
        long: f32,
        mut cap: f32,
    ) -> f32 {
        let aspect = region.bbox.height() / region.bbox.width().max(1.0);
        let strip = self.direction == Direction::Vertical
            && self.shared_top().is_none()
            && match hint {
                LayoutHint::Strip => {
                    aspect > 2.6 || (aspect > 1.4 && region.bbox.height() > long * 0.16)
                }
                LayoutHint::Auto | LayoutHint::Heading => {
                    (aspect > 2.6
                        && self.extent.height() > 3.2 * self.extent.width()
                        && (text.split_whitespace().count() <= 4 || region.source_lines == 1))
                        || (aspect > 1.7
                            && region.bbox.height() > long * 0.25
                            && text.split_whitespace().count() <= 3)
                }
                _ => false,
            };
        if !strip
            && aspect <= 1.4
            && self.slots.len() < 2
            && region.source_lines > 1
            && hint != LayoutHint::Strip
        {
            self.direction = Direction::Horizontal;
        }
        if strip && aspect > 3.0 {
            cap = cap.min(self.extent.width() * 0.90);
        }
        if strip && !flow::stackable(locale, text) {
            let [cx, cy] = self.center;
            let b = self.extent;
            self.extent = rect(
                cx + b.top - cy,
                cy + cx - b.right,
                cx + b.bottom - cy,
                cy + cx - b.left,
            );
            cap = cap.min(0.85 * b.width());
            self.direction = Direction::Horizontal;
            self.angle_degrees += 90.0;
            self.slots.clear();
        } else if self.angle_degrees != 0.0
            && region.bbox.width().max(region.bbox.height()) <= long * FLOOR_RATIO * 2.4
        {
            self.angle_degrees = 0.0;
            self.extent = region.bbox;
            self.slots.clear();
        }
        cap
    }
}

impl layout::Candidate {
    fn avoid_balloon_edge(
        &mut self,
        photo: &WorkingPhoto,
        region: &PreparedRegion,
        frame: fit::Frame,
    ) {
        if self.runs.len() != self.collision.len() || self.kind == LayoutKind::Vertical {
            return;
        }
        for (run, bounds) in self.runs.iter_mut().zip(&mut self.collision) {
            let b = run.ink;
            let mut left = 0;
            let mut right = photo.pixels.width();
            for offset in [0.2, 0.5, 0.8] {
                let y = (b.top + b.height() * offset) as u32;
                if let Some((l, r)) = measurement::paper_span(photo, region, b, y) {
                    left = left.max(l);
                    right = right.min(r);
                }
            }
            let margin = 0.18 * run.size;
            let l = left as f32 + margin;
            let r = right as f32 - margin - b.width();
            let x = if l <= r {
                b.left.clamp(l, r)
            } else {
                (l + r) * 0.5
            };
            let dx = x - b.left;
            if dx.abs() < 0.1 || dx.abs() > 0.65 * run.size {
                continue;
            }
            let next = translated(b, dx, 0.0);
            if !contains(frame.photo_bounds, next) || hits(&[next], frame.placed) {
                continue;
            }
            run.origin[0] += dx;
            run.ink = next;
            *bounds = next;
        }
    }
}

struct Placement {
    best: layout::Candidate,
    style: TextStyle,
    collision_boxes: Vec<Rect>,
    collision: bool,
    overlap_area: f32,
}

impl Placement {
    fn resolve(
        metrics: &mut DirectWriteMetrics,
        photo: &WorkingPhoto,
        region: &PreparedRegion,
        frame: fit::Frame<'_>,
        flow: &flow::Flow,
    ) -> Result<Self, String> {
        let mut select = |space: fit::Frame<'_>| {
            let mut best = space.choose(metrics, flow)?;
            if flow.hint == LayoutHint::Bubble
                && space.info.angle_degrees == 0.0
                && region.erase.is_some()
            {
                best.avoid_balloon_edge(photo, region, space);
            }
            let mut collision_boxes = best.boxes(frame.info);
            let style = tone::style(photo, region, &collision_boxes, best.size);
            if region.erase.is_some() {
                if let Some(stroke) = &style.outline {
                    for b in &mut collision_boxes {
                        *b = expanded(*b, stroke.width);
                    }
                }
            }
            let clipped = collision_boxes
                .iter()
                .any(|&b| !contains(frame.photo_bounds, b));
            let collision = clipped || hits(&collision_boxes, frame.placed) || best.overflow;
            let overlap_area = overlap_sum(&collision_boxes, frame.placed);
            Ok::<_, String>(Self {
                best,
                style,
                collision_boxes,
                collision,
                overlap_area,
            })
        };
        let first = select(frame)?;
        if !first.collision || first.best.overflow {
            return Ok(first);
        }
        let Some(stroke) = &first.style.outline else {
            return Ok(first);
        };
        let padding = stroke.width + 0.25 + 0.015 * first.best.size;
        let placed: Vec<_> = frame.placed.iter().map(|&b| expanded(b, padding)).collect();
        let bounds = expanded(frame.photo_bounds, -padding);
        if bounds.width() <= 0.0 || bounds.height() <= 0.0 {
            return Ok(first);
        }
        let retry = select(fit::Frame {
            placed: &placed,
            photo_bounds: bounds,
            ..frame
        })?;
        if !retry.collision || (!retry.best.overflow && retry.overlap_area < first.overlap_area) {
            return Ok(retry);
        }
        Ok(first)
    }
}

struct DirectWriteMetrics {
    factory: IDWriteFactory,
    fallback: IDWriteFontFallback,
    system: IDWriteFontCollection,
    collection: Option<WindowsBundledFontCollection>,
    resolver: FontResolver,
    style_key: Option<(TextStyleKey, Face)>,
    extras: HashMap<(crate::renderer::FontLanguageBucket, Face), Option<fonts::Font>>,
    ratios: HashMap<(TextStyleKey, Face), f32>,
    font_dir: Option<std::path::PathBuf>,
    active_collection: Option<IDWriteFontCollection>,
    locale: String,
    normalized_format: IDWriteTextFormat,
    cache: HashMap<String, TextMetrics>,
    formats: HashMap<u32, IDWriteTextFormat>,
    layouts: HashMap<u32, HashMap<String, IDWriteTextLayout>>,
    font_metrics: FontMetrics,
}

impl DirectWriteMetrics {
    fn new(dirs: Result<Vec<std::path::PathBuf>, String>, required: bool) -> Result<Self, String> {
        let factory: IDWriteFactory =
            unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }.map_err(dwrite_error)?;
        let (resolver, collection) = load_bundled_fonts(&factory, dirs, system_ui_language_hint());
        if required
            && collection
                .as_ref()
                .is_none_or(|collection| collection.faces() != BundledFaceSet::ALL)
        {
            return Err(format!(
                "photo bundled font loading failed: {}",
                resolver.bundled_font_failure().unwrap_or_default()
            ));
        }
        let mut system = None;
        unsafe { factory.GetSystemFontCollection(&mut system, false) }.map_err(dwrite_error)?;
        let system = system.ok_or("photo system font collection unavailable")?;
        let fallback = match &collection {
            Some(collection) => collection.font_fallback().clone(),
            None => {
                let factory2: IDWriteFactory2 = factory.cast().map_err(dwrite_error)?;
                unsafe { factory2.GetSystemFontFallback() }.map_err(dwrite_error)?
            }
        };
        let style = resolver.resolve(None, "한글");
        let (family, source, bundled) = style_font(&system, &style).map_err(dwrite_error)?;
        let active_collection = collection
            .as_ref()
            .filter(|_| bundled)
            .map(|c| c.collection().clone());
        let normalized_format = create_format(
            &factory,
            &fallback,
            active_collection.as_ref(),
            &family,
            &style.locale,
            DWRITE_FONT_WEIGHT_MEDIUM,
            METRIC_EM,
        )?;
        let mut result = Self {
            factory,
            fallback,
            system,
            collection,
            resolver,
            style_key: Some((style.style_key(), Face::Base)),
            extras: HashMap::new(),
            ratios: HashMap::new(),
            font_dir: std::env::var_os("PURIPULY_PHOTO_FONT_DIR").map(Into::into),
            active_collection,
            locale: style.locale,
            normalized_format,
            cache: HashMap::new(),
            formats: HashMap::new(),
            layouts: HashMap::new(),
            font_metrics: FontMetrics {
                family,
                source: format!("{source:?}"),
                weight: DWRITE_FONT_WEIGHT_MEDIUM.0,
                ink_ratio: 1.0,
            },
        };
        result.update_ratio()?;
        Ok(result)
    }

    fn update_ratio(&mut self) -> Result<(), String> {
        let key = self.style_key.unwrap();
        let ratio = if let Some(&cached) = self.ratios.get(&key) {
            cached
        } else {
            let ratio = self.measure(fonts::sample(key.0.bucket), 1.0)?.ink.height();
            if ratio <= 0.0 {
                return Err("photo ink measurement is empty".into());
            }
            self.ratios.insert(key, ratio);
            ratio
        };
        self.font_metrics.ink_ratio = ratio;
        Ok(())
    }

    fn select(
        &mut self,
        language: Option<&str>,
        text: &str,
        requested: Face,
        direction: Direction,
    ) -> Result<(), String> {
        let style = self.resolver.resolve(language, text);
        let mut face = if direction == Direction::Vertical && !style.bucket.is_cjk() {
            Face::Base
        } else {
            requested
        };
        let extra = if face == Face::Base {
            None
        } else {
            self.extras
                .entry((style.bucket, face))
                .or_insert_with(|| {
                    fonts::load(
                        &self.factory,
                        self.collection.as_ref()?.dir(),
                        self.font_dir.as_deref(),
                        style.bucket,
                        face,
                    )
                })
                .as_ref()
        };
        if extra.is_none() {
            face = Face::Base;
        }
        let key = (style.style_key(), face);
        if self.style_key == Some(key) {
            return Ok(());
        }
        let (family, source, collection, weight) = if let Some(font) = extra {
            let source = if face == Face::Round {
                "BundledRounded"
            } else {
                "PhotoPack"
            };
            (
                font.family.to_owned(),
                source.to_owned(),
                Some(font.collection.clone()),
                font.weight,
            )
        } else {
            let (family, source, bundled) =
                style_font(&self.system, &style).map_err(dwrite_error)?;
            let collection = self
                .collection
                .as_ref()
                .filter(|_| bundled)
                .map(|c| c.collection().clone());
            (
                family,
                format!("{source:?}"),
                collection,
                DWRITE_FONT_WEIGHT_MEDIUM,
            )
        };
        self.normalized_format = create_format(
            &self.factory,
            &self.fallback,
            collection.as_ref(),
            &family,
            &style.locale,
            weight,
            METRIC_EM,
        )?;
        self.style_key = Some(key);
        self.active_collection = collection;
        self.font_metrics.family = family;
        self.font_metrics.source = source;
        self.font_metrics.weight = weight.0;
        self.locale = style.locale;
        self.cache.clear();
        self.formats.clear();
        self.layouts.clear();
        self.update_ratio()
    }

    fn normalized_layout(&self, utf16: &[u16]) -> Result<IDWriteTextLayout, String> {
        unsafe {
            self.factory.CreateTextLayout(
                utf16,
                &self.normalized_format,
                LAYOUT_LIMIT,
                LAYOUT_LIMIT,
            )
        }
        .map_err(dwrite_error)
    }

    fn measure(&mut self, text: &str, size: f32) -> Result<TextMetrics, String> {
        let normalized = if let Some(metrics) = self.cache.get(text) {
            *metrics
        } else {
            let layout = self.normalized_layout(&text.encode_utf16().collect::<Vec<_>>())?;
            let mut metrics = DWRITE_TEXT_METRICS::default();
            unsafe { layout.GetMetrics(&mut metrics) }.map_err(dwrite_error)?;
            let overhang = unsafe { layout.GetOverhangMetrics() }.map_err(dwrite_error)?;
            let metrics = TextMetrics {
                advance: metrics.widthIncludingTrailingWhitespace / METRIC_EM,
                ink: rect(
                    -overhang.left / METRIC_EM,
                    -overhang.top / METRIC_EM,
                    (LAYOUT_LIMIT + overhang.right) / METRIC_EM,
                    (LAYOUT_LIMIT + overhang.bottom) / METRIC_EM,
                ),
            };
            self.cache.insert(text.to_owned(), metrics);
            metrics
        };
        Ok(TextMetrics {
            advance: normalized.advance * size,
            ink: rect(
                normalized.ink.left * size,
                normalized.ink.top * size,
                normalized.ink.right * size,
                normalized.ink.bottom * size,
            ),
        })
    }

    fn create_layout(&mut self, text: &str, size: f32) -> Result<IDWriteTextLayout, String> {
        if let Some(layout) = self
            .layouts
            .get(&size.to_bits())
            .and_then(|layouts| layouts.get(text))
        {
            return Ok(layout.clone());
        }
        let format = if let Some(format) = self.formats.get(&size.to_bits()) {
            format.clone()
        } else {
            let format = create_format(
                &self.factory,
                &self.fallback,
                self.active_collection.as_ref(),
                &self.font_metrics.family,
                &self.locale,
                DWRITE_FONT_WEIGHT(self.font_metrics.weight),
                size,
            )?;
            self.formats.insert(size.to_bits(), format.clone());
            format
        };
        let layout = unsafe {
            self.factory.CreateTextLayout(
                &text.encode_utf16().collect::<Vec<_>>(),
                &format,
                LAYOUT_LIMIT,
                LAYOUT_LIMIT,
            )
        }
        .map_err(dwrite_error)?;
        self.layouts
            .entry(size.to_bits())
            .or_default()
            .insert(text.to_owned(), layout.clone());
        Ok(layout)
    }
}

fn style_font(
    system: &IDWriteFontCollection,
    style: &ResolvedFontStyle,
) -> windows::core::Result<(String, FontSource, bool)> {
    if style.source == FontSource::BundledNotoMedium {
        return Ok((style.family_name.to_owned(), style.source, true));
    }
    for family in style
        .system_fallback_families()
        .iter()
        .copied()
        .filter(|family| *family != "DirectWrite system fallback")
    {
        let wide = utf16(family);
        let mut index = 0;
        let mut exists = false.into();
        unsafe { system.FindFamilyName(PCWSTR::from_raw(wide.as_ptr()), &mut index, &mut exists) }?;
        if exists.as_bool() {
            return Ok((family.to_owned(), FontSource::SystemFont, false));
        }
    }
    Ok((
        "Segoe UI".to_owned(),
        FontSource::SystemFallbackSentinel,
        false,
    ))
}

fn create_format(
    factory: &IDWriteFactory,
    fallback: &IDWriteFontFallback,
    collection: Option<&IDWriteFontCollection>,
    family: &str,
    locale: &str,
    weight: DWRITE_FONT_WEIGHT,
    size: f32,
) -> Result<IDWriteTextFormat, String> {
    let family = utf16(family);
    let locale = utf16(locale);
    let format = unsafe {
        factory.CreateTextFormat(
            PCWSTR::from_raw(family.as_ptr()),
            collection,
            weight,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            size,
            PCWSTR::from_raw(locale.as_ptr()),
        )
    }
    .map_err(dwrite_error)?;
    unsafe { format.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP) }.map_err(dwrite_error)?;
    let format1: IDWriteTextFormat1 = format.cast().map_err(dwrite_error)?;
    unsafe { format1.SetFontFallback(fallback) }.map_err(dwrite_error)?;
    Ok(format)
}

fn utf16(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}
fn dwrite_error(error: windows::core::Error) -> String {
    format!("photo DirectWrite failed ({:?})", error.code())
}
fn rect(left: f32, top: f32, right: f32, bottom: f32) -> Rect {
    Rect {
        left,
        top,
        right,
        bottom,
    }
}
fn expanded(b: Rect, margin: f32) -> Rect {
    rect(
        b.left - margin,
        b.top - margin,
        b.right + margin,
        b.bottom + margin,
    )
}
fn translated(bounds: Rect, x: f32, y: f32) -> Rect {
    rect(
        bounds.left + x,
        bounds.top + y,
        bounds.right + x,
        bounds.bottom + y,
    )
}
fn union(a: Rect, b: Rect) -> Rect {
    rect(
        a.left.min(b.left),
        a.top.min(b.top),
        a.right.max(b.right),
        a.bottom.max(b.bottom),
    )
}
fn contains(outer: Rect, inner: Rect) -> bool {
    inner.left >= outer.left
        && inner.top >= outer.top
        && inner.right <= outer.right
        && inner.bottom <= outer.bottom
}
fn overlap(a: Rect, b: Rect) -> f32 {
    (a.right.min(b.right) - a.left.max(b.left)).max(0.0)
        * (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0.0)
}
fn overlap_sum(boxes: &[Rect], placed: &[Rect]) -> f32 {
    boxes
        .iter()
        .flat_map(|&b| placed.iter().map(move |&p| overlap(b, p)))
        .sum()
}
fn hits(boxes: &[Rect], placed: &[Rect]) -> bool {
    boxes.iter().any(|&b| {
        placed.iter().any(|&p| {
            overlap(b, p)
                > 0.02
                    * (b.width() * b.height())
                        .min(p.width() * p.height())
                        .max(1.0)
        })
    })
}

fn image_bounds(bounds: Rect, info: &SourceMeasurement) -> Rect {
    if info.angle_degrees == 0.0 {
        return bounds;
    }
    let (s, c) = info.angle_degrees.to_radians().sin_cos();
    let mut result = rect(
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    for [x, y] in [
        [bounds.left, bounds.top],
        [bounds.right, bounds.top],
        [bounds.right, bounds.bottom],
        [bounds.left, bounds.bottom],
    ] {
        let dx = x - info.center[0];
        let dy = y - info.center[1];
        let px = c * dx - s * dy + info.center[0];
        let py = s * dx + c * dy + info.center[1];
        result.left = result.left.min(px);
        result.right = result.right.max(px);
        result.top = result.top.min(py);
        result.bottom = result.bottom.max(py);
    }
    result
}
