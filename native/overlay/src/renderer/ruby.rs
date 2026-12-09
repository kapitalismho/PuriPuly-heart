use super::*;
use crate::readings::ReadingSpan;
use crate::renderer::types::RetainedLine;
use std::ops::Range;
use windows::core::Result;
use windows::Win32::Graphics::DirectWrite::{
    IDWriteTextLayout1, DWRITE_CLUSTER_METRICS, DWRITE_HIT_TEST_METRICS,
    DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_RANGE,
};

pub(super) struct Rows {
    pub lines: Vec<CachedLineLayoutTemplate>,
    pub truncated: bool,
}

struct Font<'a> {
    engine: &'a DirectWriteLayoutEngine,
    policy: &'a CaptionLayoutPolicy,
    style: &'a DirectWriteResolvedTextStyle,
    size: f32,
    width: f32,
}

impl Font<'_> {
    fn shape(&self, text: &str) -> Result<Shape> {
        let (layout, style) = self.engine.create_text_layout_for_resolved_style(
            self.policy,
            self.style,
            text,
            self.size,
            self.width,
            self.size * 1.6,
            DWRITE_WORD_WRAPPING_NO_WRAP,
            None,
        )?;
        unsafe {
            layout.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING)?;
        }
        Ok(Shape {
            layout,
            style,
            spacing: Vec::new(),
        })
    }
}

struct Shape {
    layout: IDWriteTextLayout,
    style: TextStyleDescriptor,
    spacing: Vec<(u32, u32, u32, u32)>,
}

impl Shape {
    fn width(&self) -> Result<f32> {
        let mut metrics = DWRITE_TEXT_METRICS::default();
        unsafe {
            self.layout.GetMetrics(&mut metrics)?;
        }
        Ok(metrics.widthIncludingTrailingWhitespace)
    }

    fn hit(&self, offset: u32, trailing: bool) -> Result<(f32, DWRITE_TEXT_RANGE)> {
        let (mut x, mut y) = (0.0, 0.0);
        let mut hit = DWRITE_HIT_TEST_METRICS::default();
        unsafe {
            self.layout
                .HitTestTextPosition(offset, trailing, &mut x, &mut y, &mut hit)?;
        }
        Ok((
            x,
            DWRITE_TEXT_RANGE {
                startPosition: hit.textPosition,
                length: hit.length,
            },
        ))
    }

    fn extent(&self, positions: &Range<u32>) -> Result<(f32, f32)> {
        let a = self.hit(positions.start, false)?.0;
        let b = self.hit(positions.end - 1, true)?.0;
        Ok((a.min(b), a.max(b)))
    }

    fn space(&mut self, range: DWRITE_TEXT_RANGE, before: f32, after: f32) {
        self.spacing.push((
            range.startPosition,
            range.length,
            before.to_bits(),
            after.to_bits(),
        ));
    }

    fn apply_spacing(&self) -> Result<()> {
        if self.spacing.is_empty() {
            return Ok(());
        }
        let layout = self.layout.cast::<IDWriteTextLayout1>()?;
        for &(start, length, before, after) in &self.spacing {
            let range = DWRITE_TEXT_RANGE {
                startPosition: start,
                length,
            };
            unsafe {
                layout.SetCharacterSpacing(
                    f32::from_bits(before),
                    f32::from_bits(after),
                    0.0,
                    range,
                )?;
            }
        }
        Ok(())
    }

    fn line(
        self,
        text: String,
        role: LineRole,
        x: f32,
        y: f32,
        size: f32,
    ) -> Result<CachedLineLayoutTemplate> {
        let width = self.width()?;
        let over = unsafe { self.layout.GetOverhangMetrics()? };
        let bounds = VisualBounds::new(
            x - over.left - TEXT_OUTLINE_OVERHANG_PX,
            y - over.top - TEXT_OUTLINE_OVERHANG_PX,
            x + unsafe { self.layout.GetMaxWidth() } + over.right + TEXT_OUTLINE_OVERHANG_PX,
            y + unsafe { self.layout.GetMaxHeight() } + over.bottom + TEXT_OUTLINE_OVERHANG_PX,
        );
        Ok(CachedLineLayoutTemplate {
            text,
            role,
            style_key: self.style.style_key,
            style: self.style,
            width_px: width,
            origin_x: x,
            origin_y: y,
            font_size_px: size,
            visual_bounds: bounds,
            retained: Some(RetainedLine {
                layout: self.layout,
                spacing: self.spacing.into(),
            }),
        })
    }
}

#[derive(Clone)]
struct Cell<'a> {
    bytes: Range<usize>,
    utf16: Range<u32>,
    width: f32,
    reading: Option<(&'a str, f32)>,
    newline: bool,
    blank: bool,
}

fn atoms(source: &str, shape: &Shape) -> Result<Vec<Cell<'static>>> {
    const DWRITE_CLUSTER_IS_NEWLINE: u16 = 1 << 2;
    let mut metrics = vec![DWRITE_CLUSTER_METRICS::default(); source.encode_utf16().count()];
    let mut count = 0;
    unsafe {
        shape
            .layout
            .GetClusterMetrics(Some(&mut metrics), &mut count)?;
    }
    let mut clusters = metrics[..count as usize].iter();
    let (mut cluster_end, mut utf16, mut start_utf16, mut start_byte, mut width) =
        (0u32, 0, 0, 0, 0.0);
    let mut newline = false;
    let mut atoms = Vec::new();
    for (byte, grapheme) in source.grapheme_indices(true) {
        utf16 += grapheme.encode_utf16().count() as u32;
        while cluster_end < utf16 {
            let cluster = clusters
                .next()
                .expect("DirectWrite clusters cover the layout");
            cluster_end += u32::from(cluster.length);
            width += cluster.width;
            newline |= cluster._bitfield & DWRITE_CLUSTER_IS_NEWLINE != 0;
        }
        if cluster_end == utf16 {
            let end = byte + grapheme.len();
            let text = &source[start_byte..end];
            atoms.push(Cell {
                bytes: start_byte..end,
                utf16: start_utf16..utf16,
                width,
                reading: None,
                newline,
                blank: text.chars().all(char::is_whitespace),
            });
            (start_byte, start_utf16, width) = (end, utf16, 0.0);
            newline = false;
        }
    }
    Ok(atoms)
}

fn cells<'a>(
    source: &str,
    spans: &'a [ReadingSpan],
    base: &Font<'_>,
    ruby: &Font<'_>,
    annotate: bool,
) -> Result<Vec<Cell<'a>>> {
    let mut cells: Vec<Cell<'a>> = atoms(source, &base.shape(source)?)?;
    let mut words = String::new();
    let mut ranges = Vec::new();
    let (mut byte, mut position) = (0, 0u32);
    for span in spans {
        let start = byte;
        byte += span.text.len();
        if let Some(word) = &span.reading {
            let left = position;
            if annotate {
                words.push_str(word);
            }
            position += if annotate {
                word.encode_utf16().count() as u32
            } else {
                0
            };
            ranges.push((start..byte, left..position, word.as_str()));
            if annotate {
                words.push(' ');
                position += 1;
            }
        }
    }
    if ranges.is_empty() {
        return Ok(cells);
    }
    let reading_shape = annotate.then(|| ruby.shape(&words)).transpose()?;
    let (mut read, mut write) = (0, 0);
    for (bytes, positions, word) in ranges {
        while read < cells.len() && cells[read].bytes.start < bytes.start {
            cells.swap(write, read);
            write += 1;
            read += 1;
        }
        if read == cells.len() || cells[read].bytes.start != bytes.start {
            continue;
        }
        let end = read + cells[read..].partition_point(|c| c.bytes.end <= bytes.end);
        if end == read
            || cells[end - 1].bytes.end != bytes.end
            || cells[read..end].iter().any(|cell| cell.newline)
        {
            continue;
        }
        let width: f32 = cells[read..end].iter().map(|c| c.width).sum();
        let reading = if let Some(shape) = &reading_shape {
            let (left, right) = shape.extent(&positions)?;
            Some(right - left)
        } else {
            None
        };
        let pair = reading.map_or(width, |w| width.max(w + TEXT_OUTLINE_OVERHANG_PX * 2.0));
        if pair <= base.width {
            let utf16 = cells[read].utf16.start..cells[end - 1].utf16.end;
            cells[write] = Cell {
                bytes,
                utf16,
                width: pair,
                reading: reading.map(|w| (word, w)),
                newline: false,
                blank: false,
            };
            write += 1;
            read = end;
        }
    }
    while read < cells.len() {
        cells.swap(write, read);
        write += 1;
        read += 1;
    }
    cells.truncate(write);
    Ok(cells)
}

struct Word<'a> {
    text: &'a str,
    width: f32,
    range: Range<u32>,
}

fn line_pair(
    source: &str,
    line: &[Cell<'_>],
    ellipsis: bool,
    base: &Font<'_>,
    ruby: &Font<'_>,
    role: LineRole,
    y: f32,
) -> Result<(CachedLineLayoutTemplate, Option<CachedLineLayoutTemplate>)> {
    let bytes = line.first().map_or(0, |c| c.bytes.start)..line.last().map_or(0, |c| c.bytes.end);
    let mut text = source[bytes].to_owned();
    if ellipsis {
        text.push('…');
    }
    let mut shape = base.shape(&text)?;
    let base_start = line.first().map_or(0, |c| c.utf16.start);
    let mut words = Vec::new();
    for cell in line {
        let Some((text, width)) = cell.reading else {
            continue;
        };
        let range = cell.utf16.start - base_start..cell.utf16.end - base_start;
        let (left, first) = shape.hit(range.start, false)?;
        let (right, last) = shape.hit(range.end - 1, true)?;
        let pad = ((width + TEXT_OUTLINE_OVERHANG_PX * 2.0 - (right - left).abs()) * 0.5).max(0.0);
        if pad > 0.0 {
            if first.startPosition == last.startPosition {
                shape.space(first, pad, pad);
            } else {
                shape.space(first, pad, 0.0);
                shape.space(last, 0.0, pad);
            }
        }
        words.push(Word { text, width, range });
    }
    shape.apply_spacing()?;
    let x = base.policy.strip_horizontal_padding_px() as f32 + (base.width - shape.width()?) * 0.5;
    let mut positions = Vec::with_capacity(words.len());
    for word in &words {
        let (left, right) = shape.extent(&word.range)?;
        positions.push(((left + right - word.width) * 0.5, word));
    }
    positions.sort_by(|a, b| a.0.total_cmp(&b.0));
    let line = shape.line(text, role, x, y, base.size)?;
    let Some(&(first_x, _)) = positions.first() else {
        return Ok((line, None));
    };
    let mut text = String::new();
    let mut gaps = Vec::new();
    let (mut offset, mut end_x) = (0u32, first_x);
    for (i, (left, word)) in positions.iter().copied().enumerate() {
        if i > 0 {
            gaps.push((offset, (left - end_x).max(0.0)));
            text.push(' ');
            offset += 1;
        }
        text.push_str(word.text);
        offset += word.text.encode_utf16().count() as u32;
        end_x = left + word.width;
    }
    let mut lane = ruby.shape(&text)?;
    if !gaps.is_empty() {
        let space = ruby.shape(" ")?.width()?;
        for (start, gap) in gaps {
            lane.space(
                DWRITE_TEXT_RANGE {
                    startPosition: start,
                    length: 1,
                },
                0.0,
                gap - space,
            );
        }
        lane.apply_spacing()?;
    }
    if let Some(maps) = &base.engine.diagnostic_guide_units {
        let mut start = 0;
        let ranges = positions
            .iter()
            .map(|(_, word)| {
                let end = start + word.text.encode_utf16().count() as u32;
                let source = base_start + word.range.start..base_start + word.range.end;
                let guide = start..end;
                start = end + 1;
                (source, guide)
            })
            .collect();
        maps.borrow_mut().push(GuideUnitMap {
            layout: lane.layout.clone(),
            ranges,
        });
    }
    let reading_role = if role == LineRole::Primary {
        LineRole::PrimaryReading
    } else {
        LineRole::SecondaryReading
    };
    Ok((
        line,
        Some(lane.line(text, reading_role, x + first_x, y, ruby.size)?),
    ))
}

pub(super) struct Role<'a> {
    pub style: &'a DirectWriteResolvedTextStyle,
    pub source: &'a str,
    pub spans: &'a [ReadingSpan],
    pub annotate: bool,
    pub role: LineRole,
    pub size: f32,
    pub reading_size: f32,
    pub budget: usize,
    pub top: f32,
    pub stride: f32,
}

pub(super) fn rows(
    engine: &DirectWriteLayoutEngine,
    policy: &CaptionLayoutPolicy,
    width: f32,
    spec: Role<'_>,
    readings: &mut Vec<CachedLineLayoutTemplate>,
) -> Result<Rows> {
    let Role {
        style,
        source,
        spans,
        annotate,
        role,
        size,
        reading_size,
        budget,
        top,
        stride,
    } = spec;
    let language = if spans.iter().any(|s| s.language.as_deref() == Some("ja")) {
        "ja"
    } else {
        "en"
    };
    let reading_style = engine.resolve_text_style(policy, Some(language), "");
    let base = Font {
        engine,
        policy,
        style,
        size,
        width,
    };
    let ruby = Font {
        style: &reading_style,
        size: reading_size,
        ..base
    };
    let all = cells(source, spans, &base, &ruby, annotate)?;
    let mut cells = all.as_slice();
    while cells.last().is_some_and(|c| c.blank) {
        cells = &cells[..cells.len() - 1];
    }
    let mut lines = Vec::with_capacity(budget);
    while !cells.is_empty() && lines.len() < budget {
        let skip = cells.iter().take_while(|c| c.blank && !c.newline).count();
        cells = &cells[skip..];
        if cells.is_empty() {
            break;
        }
        let mut used = 0.0;
        let mut end = cells
            .iter()
            .take_while(|c| {
                used += c.width;
                !c.newline && used <= width
            })
            .count();
        let y = top + lines.len() as f32 * stride;
        loop {
            let next = end + usize::from(cells.get(end).is_some_and(|c| c.newline));
            let overflow = next == 0 || (next < cells.len() && lines.len() + 1 == budget);
            let mut visible = end;
            while visible > 0 && cells[visible - 1].blank {
                visible -= 1;
            }
            let (line, lane) =
                line_pair(source, &cells[..visible], overflow, &base, &ruby, role, y)?;
            if line.width_px > width && end > 0 {
                end -= 1;
                continue;
            }
            lines.push(line);
            readings.extend(lane);
            if overflow {
                return Ok(Rows {
                    lines,
                    truncated: true,
                });
            }
            cells = &cells[next..];
            break;
        }
    }
    Ok(Rows {
        lines,
        truncated: !cells.is_empty(),
    })
}
