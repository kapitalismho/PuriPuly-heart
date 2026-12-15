use super::flow::Flow;
use super::{
    contains, hits, image_bounds, rect, translated, union, DirectWriteMetrics, Direction,
    LayoutHint, LayoutKind, Rect, SourceMeasurement,
};

#[derive(Clone)]
pub(super) struct Run {
    pub text: String,
    pub size: f32,
    pub origin: [f32; 2],
    pub ink: Rect,
}

#[derive(Clone)]
pub(super) struct Candidate {
    pub runs: Vec<Run>,
    pub collision: Vec<Rect>,
    pub size: f32,
    pub kind: LayoutKind,
    pub overflow: bool,
}

impl Candidate {
    pub(super) fn shift(&mut self, dx: f32, dy: f32) {
        for run in &mut self.runs {
            run.origin[0] += dx;
            run.origin[1] += dy;
            run.ink = translated(run.ink, dx, dy);
        }
        for b in &mut self.collision {
            *b = translated(*b, dx, dy);
        }
    }

    pub(super) fn settled(
        mut self,
        info: &SourceMeasurement,
        region: Rect,
        placed: &[Rect],
        bounds: Rect,
        keep_axis: bool,
    ) -> Option<Self> {
        let fits = |candidate: &Self| {
            let boxes = candidate.boxes(info);
            boxes.iter().all(|&b| contains(bounds, b)) && !hits(&boxes, placed)
        };
        if fits(&self) {
            return Some(self);
        }
        if self.kind != LayoutKind::Horizontal {
            return None;
        }
        let ink = self.collision.iter().copied().reduce(union)?;
        let (left, right) = (region.left - ink.left, region.right - ink.right);
        let (up, down) = (region.top - ink.top, region.bottom - ink.bottom);
        let mut last = (0.0, 0.0);
        for (x, y) in [
            (0.0, 0.5 * down),
            (0.0, 0.5 * up),
            (0.0, down),
            (0.0, up),
            (left, 0.0),
            (right, 0.0),
            (left, down),
            (right, down),
            (left, up),
            (right, up),
        ] {
            if keep_axis && x.abs() > self.size * 0.5 {
                continue;
            }
            if (x - last.0).abs() + (y - last.1).abs() < 0.25 {
                continue;
            }
            self.shift(x - last.0, y - last.1);
            if fits(&self) {
                return Some(self);
            }
            last = (x, y);
        }
        None
    }

    pub fn boxes(&self, info: &SourceMeasurement) -> Vec<Rect> {
        let mut boxes = Vec::with_capacity(self.collision.len());
        for &b in &self.collision {
            let steps = if info.angle_degrees % 90.0 == 0.0 {
                1
            } else {
                (2.0 * b.width() / b.height().max(1.0))
                    .ceil()
                    .clamp(1.0, 24.0) as usize
            };
            for i in 0..steps {
                let x = |n: usize| b.left + b.width() * n as f32 / steps as f32;
                boxes.push(image_bounds(rect(x(i), b.top, x(i + 1), b.bottom), info));
            }
        }
        boxes
    }
}

pub(super) fn layout(
    metrics: &mut DirectWriteMetrics,
    flow: &Flow,
    lines: &[&str],
    info: &SourceMeasurement,
    (region, kind): (Rect, LayoutKind),
    size: f32,
    strict: bool,
) -> Result<Option<Candidate>, String> {
    let mut output = match kind {
        LayoutKind::Horizontal => horizontal(metrics, flow, info, region, size, !strict)?,
        LayoutKind::Vertical => vertical(metrics, &flow.text, region, size)?,
        LayoutKind::Lines => {
            if strict && info.direction == Direction::Horizontal && info.slots.len() >= 2 {
                if let Some(fitted) = flow.fit_slots(&info.slots, size) {
                    source_lines(metrics, &fitted, info, size, flow.hint)?
                } else if lines.len() == info.slots.len() {
                    source_lines(metrics, lines, info, size, flow.hint)?
                } else {
                    None
                }
            } else if lines.len() == info.slots.len() {
                source_lines(metrics, lines, info, size, flow.hint)?
            } else {
                None
            }
        }
    };
    let Some(candidate) = &mut output else {
        return Ok(None);
    };
    let mut overflow = candidate.overflow
        || candidate.runs.iter().any(|run| !contains(region, run.ink))
        || candidate
            .collision
            .iter()
            .any(|&bounds| !contains(region, bounds));
    if kind == LayoutKind::Lines {
        overflow |= candidate
            .collision
            .iter()
            .zip(&info.slots)
            .any(|(&bounds, &slot)| !contains(slot, bounds));
    }
    candidate.overflow = overflow;
    if strict && overflow {
        return Ok(None);
    }
    Ok(output)
}

fn horizontal(
    metrics: &mut DirectWriteMetrics,
    flow: &Flow,
    info: &SourceMeasurement,
    region: Rect,
    size: f32,
    emergency: bool,
) -> Result<Option<Candidate>, String> {
    let limit = region.width() / size;
    let preferred = if flow.hint == LayoutHint::Bubble && region.width() > info.extent.width() {
        (info.extent.width() / size - 0.5).max(limit * 0.65)
    } else {
        limit
    };
    let Some(lines) = flow.wrap_with_margin(limit, preferred, emergency) else {
        return Ok(None);
    };
    horizontal_lines(metrics, flow, info, region, size, &lines)
}

pub(super) fn horizontal_lines(
    metrics: &mut DirectWriteMetrics,
    flow: &Flow,
    info: &SourceMeasurement,
    region: Rect,
    size: f32,
    lines: &[&str],
) -> Result<Option<Candidate>, String> {
    let alignment = if flow.indent > 0.0 {
        Alignment::Left
    } else {
        alignment(info, lines.len(), flow.hint)
    };
    let pitch = if flow.indent > 0.0 {
        size * 1.10
    } else if flow.hint == LayoutHint::Bubble {
        size * 1.15
    } else if lines.len() > 1 {
        ((region.height() - size * 0.96) / (lines.len() - 1) as f32).clamp(size * 1.12, size * 1.35)
    } else {
        size
    };
    if lines.is_empty() {
        return Ok(None);
    }
    let mut runs = Vec::with_capacity(lines.len());
    let mut top = f32::INFINITY;
    let mut bottom = f32::NEG_INFINITY;
    for (i, &line) in lines.iter().enumerate() {
        let measured = metrics.measure(line, size)?;
        let x = alignment.origin(region, measured.ink)
            + if i > 0 {
                flow.hanging_indent(line) * size
            } else {
                0.0
            };
        let y = i as f32 * pitch;
        let ink = translated(measured.ink, x, y);
        top = top.min(ink.top);
        bottom = bottom.max(ink.bottom);
        runs.push(Run {
            text: line.to_owned(),
            size,
            origin: [x, y],
            ink,
        });
    }
    let dy = (region.top + region.bottom - top - bottom) / 2.0;
    let mut collision = Vec::with_capacity(runs.len());
    for run in &mut runs {
        run.origin[1] += dy;
        run.ink = translated(run.ink, 0.0, dy);
        collision.push(run.ink);
    }
    Ok(Some(Candidate {
        runs,
        collision,
        size,
        kind: LayoutKind::Horizontal,
        overflow: false,
    }))
}

#[derive(Clone, Copy)]
pub(super) enum Alignment {
    Left,
    Center,
    Right,
}

impl super::Placement {
    pub(super) fn align_heading(
        &mut self,
        edge: Alignment,
        frame: super::fit::Frame<'_>,
        paint: impl FnOnce(Rect) -> super::TextStyle,
    ) {
        let [run] = self.best.runs.as_slice() else {
            return;
        };
        let info = frame.info;
        if info.direction != Direction::Horizontal || info.angle_degrees != 0.0 {
            return;
        }
        let row = match info.slots.as_slice() {
            [] => info.extent,
            [slot] => *slot,
            _ => return,
        };
        let ink = run.ink;
        let dx = edge.origin(row, self.collision_boxes[0]);
        if dx.abs() < 1.0 || ink.left < row.left || ink.right > row.right {
            return;
        }
        let next = translated(ink, dx, 0.0);
        let style = paint(next);
        let bounds = super::expanded(next, style.outline.as_ref().map_or(0.0, |s| s.width));
        if contains(union(frame.model_box, row), bounds)
            && contains(frame.photo_bounds, super::expanded(bounds, 1.0))
            && frame
                .placed
                .iter()
                .all(|&b| super::overlap(bounds, b) == 0.0)
        {
            self.best.shift(dx, 0.0);
            self.style = style;
            self.collision_boxes[0] = bounds;
            self.overlap_area = 0.0;
        }
    }
}

impl Alignment {
    fn origin(self, region: Rect, ink: Rect) -> f32 {
        match self {
            Self::Left => region.left - ink.left,
            Self::Center => (region.left + region.right - ink.left - ink.right) * 0.5,
            Self::Right => region.right - ink.right,
        }
    }
}

fn alignment(info: &SourceMeasurement, count: usize, hint: LayoutHint) -> Alignment {
    match hint {
        LayoutHint::Left | LayoutHint::Item => return Alignment::Left,
        LayoutHint::Right => return Alignment::Right,
        LayoutHint::Center | LayoutHint::Bubble | LayoutHint::Strip => return Alignment::Center,
        _ => {}
    }
    if info.direction == Direction::Vertical || count < 2 {
        return Alignment::Center;
    }
    let spread = |side: fn(&Rect) -> f32| {
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for slot in &info.slots {
            low = low.min(side(slot));
            high = high.max(side(slot));
        }
        high - low
    };
    let left = spread(|b| b.left);
    let right = spread(|b| b.right);
    let center = spread(|b| (b.left + b.right) * 0.5);
    if info.slots.len() >= 2 && center > 0.22 * info.glyph_size {
        if left < center * 0.75 && left < right {
            return Alignment::Left;
        }
        if right < center * 0.75 && right < left {
            return Alignment::Right;
        }
    }
    Alignment::Center
}

fn source_lines(
    metrics: &mut DirectWriteMetrics,
    lines: &[&str],
    info: &SourceMeasurement,
    size: f32,
    hint: LayoutHint,
) -> Result<Option<Candidate>, String> {
    let mut runs = Vec::new();
    let mut collision = Vec::new();
    let alignment = alignment(info, lines.len(), hint);
    for (&line, &slot) in lines.iter().zip(&info.slots) {
        if info.direction == Direction::Vertical {
            let cells = vertical_cells(line);
            if let Some(bounds) = column(
                metrics,
                &cells,
                (slot.left + slot.right) / 2.0,
                slot.top,
                (info.slots.len() == 1 || hint == LayoutHint::Strip).then_some(slot.height()),
                size,
                &mut runs,
            )? {
                collision.push(bounds);
            }
        } else {
            let measured = metrics.measure(line, size)?;
            let x = alignment.origin(slot, measured.ink);
            let y = (slot.top + slot.bottom - measured.ink.top - measured.ink.bottom) * 0.5;
            let ink = translated(measured.ink, x, y);
            let origin = [x, y];
            collision.push(ink);
            runs.push(Run {
                text: line.to_owned(),
                size,
                origin,
                ink,
            });
        }
    }
    if runs.is_empty() {
        return Ok(None);
    }
    Ok(Some(Candidate {
        runs,
        collision,
        size,
        kind: LayoutKind::Lines,
        overflow: false,
    }))
}

fn vertical(
    metrics: &mut DirectWriteMetrics,
    text: &str,
    region: Rect,
    size: f32,
) -> Result<Option<Candidate>, String> {
    let per_column = (region.height() / (size * 1.05)).floor().max(1.0) as usize;
    let columns = vertical_columns(text, per_column);
    if columns.is_empty() {
        return Ok(None);
    }
    let width = columns.len() as f32 * size * 1.15 - size * 0.15;
    let mut xc = (region.left + region.right + width - size) / 2.0;
    let mut runs = Vec::new();
    let mut collision = Vec::with_capacity(columns.len());
    let height = (columns.len() == 1).then_some(region.height());
    for cells in columns {
        if let Some(bounds) = column(metrics, &cells, xc, region.top, height, size, &mut runs)? {
            collision.push(bounds);
        }
        xc -= size * 1.15;
    }
    let overflow = width > region.width();
    Ok(Some(Candidate {
        runs,
        collision,
        size,
        kind: LayoutKind::Vertical,
        overflow,
    }))
}

fn column(
    metrics: &mut DirectWriteMetrics,
    cells: &[String],
    xc: f32,
    top: f32,
    height: Option<f32>,
    size: f32,
    runs: &mut Vec<Run>,
) -> Result<Option<Rect>, String> {
    let spaces = cells.iter().filter(|s| s.as_str() == " ").count();
    let letters = (cells.len() - spaces).max(1) as f32;
    let gap = spaces as f32 * size * 0.4;
    let pitch = match height {
        Some(h) if letters >= 4.0 && h > size * letters * 1.55 => {
            ((h - gap) / letters).clamp(size * 1.05, size * 1.8)
        }
        Some(h) => ((h - gap) / letters).clamp(size * 1.05, size * 1.28),
        None => size * 1.05,
    };
    let first = runs.len();
    let mut y = top;
    let mut bounds: Option<Rect> = None;
    for cell in cells {
        if cell == " " {
            y += size * 0.4;
            continue;
        }
        let cell_size = size * if cell.chars().count() == 2 { 0.75 } else { 1.0 };
        let measured = metrics.measure(cell, cell_size)?;
        let origin = [
            xc - (measured.ink.left + measured.ink.right) / 2.0,
            y - measured.ink.top,
        ];
        let ink = translated(measured.ink, origin[0], origin[1]);
        bounds = Some(bounds.map_or(ink, |bounds| union(bounds, ink)));
        runs.push(Run {
            text: cell.clone(),
            size: cell_size,
            origin,
            ink,
        });
        y += pitch;
    }
    if let (Some(h), Some(b)) = (height, bounds) {
        let dy = top + 0.5 * (h - b.height()) - b.top;
        for run in &mut runs[first..] {
            run.ink = translated(run.ink, 0.0, dy);
            run.origin[1] += dy;
        }
        return Ok(Some(translated(b, 0.0, dy)));
    }
    Ok(bounds)
}

pub(super) fn vertical_cells(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut cells = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if i + 1 < chars.len()
            && ((matches!(ch, '!' | '?') && matches!(chars[i + 1], '!' | '?'))
                || (ch.is_numeric()
                    && chars[i + 1].is_numeric()
                    && (i + 2 == chars.len() || !chars[i + 2].is_numeric())))
        {
            cells.push([ch, chars[i + 1]].iter().collect());
            i += 2;
            continue;
        }
        let form = match ch {
            '「' | '\'' | '‘' => '﹁',
            '」' | '’' => '﹂',
            '『' | '“' => '﹃',
            '』' | '”' => '﹄',
            '（' | '(' => '︵',
            '）' | ')' => '︶',
            '…' => '︙',
            '‥' => '︰',
            'ー' | '—' | '-' => '│',
            '〈' => '︿',
            '〉' => '﹀',
            '《' => '︽',
            '》' => '︾',
            '、' => '︑',
            '。' | '.' => '︒',
            ',' | '，' => '︐',
            ':' => '︓',
            ';' => '︔',
            '!' => '︕',
            '?' => '︖',
            '[' => '﹇',
            ']' => '﹈',
            '{' => '︷',
            '}' => '︸',
            '~' | '～' => '︴',
            _ => ch,
        };
        cells.push(form.to_string());
        i += 1;
    }
    cells
}

fn vertical_columns(text: &str, per_column: usize) -> Vec<Vec<String>> {
    let mut columns = Vec::new();
    let mut current: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        let cells = vertical_cells(word);
        if cells.is_empty() {
            continue;
        }
        let need = cells.len() + usize::from(!current.is_empty());
        if !current.is_empty() && current.len() + need > per_column {
            columns.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(" ".into());
        }
        for cell in cells {
            if current.len() == per_column {
                columns.push(std::mem::take(&mut current));
            }
            current.push(cell);
        }
    }
    if !current.is_empty() {
        columns.push(current);
    }
    columns
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::photo::typeset::{fit::Frame, OutlineStyle, Placement, TextStyle};

    #[test]
    fn heading_edges_move_only_a_single_run_still_in_its_row() {
        let area = rect(20.0, 30.0, 180.0, 60.0);
        let info = SourceMeasurement {
            angle_degrees: 0.0,
            direction: Direction::Horizontal,
            extent: area,
            slots: vec![area],
            glyph_size: 30.0,
            center: [100.0, 45.0],
        };
        let frame = Frame {
            info: &info,
            model_box: rect(18.0, 27.0, 182.0, 65.0),
            floor: 19.2,
            hard_floor: 16.1,
            cap: 32.0,
            placed: &[],
            photo_bounds: rect(0.0, 0.0, 240.0, 120.0),
        };
        let ink = rect(70.0, 31.0, 130.0, 62.0);
        let run = Run {
            text: "체험".into(),
            size: 32.0,
            origin: [69.0, 28.0],
            ink,
        };
        let original = Candidate {
            runs: vec![run.clone()],
            collision: vec![ink],
            size: run.size,
            kind: LayoutKind::Horizontal,
            overflow: false,
        };
        let plain = |_| TextStyle {
            fill: [0; 3],
            outline: None,
        };
        let title = || Placement {
            best: original.clone(),
            style: plain(ink),
            collision_boxes: vec![ink],
            collision: false,
            overlap_area: 0.0,
        };
        let mut aligned = title();
        aligned.align_heading(Alignment::Left, frame, plain);
        assert_eq!(aligned.best.runs[0].origin, [19.0, 28.0]);
        assert_eq!(aligned.collision_boxes, [rect(20.0, 31.0, 80.0, 62.0)]);
        aligned.align_heading(Alignment::Right, frame, plain);
        assert_eq!(aligned.best.runs[0].ink, rect(120.0, 31.0, 180.0, 62.0));

        let mut outlined = title();
        outlined.collision_boxes[0] = rect(68.0, 29.0, 132.0, 64.0);
        outlined.align_heading(Alignment::Left, frame, |_| TextStyle {
            fill: [255; 3],
            outline: Some(OutlineStyle {
                color: [0; 3],
                width: 2.0,
            }),
        });
        assert_eq!(outlined.best.runs[0].ink.left, 22.0);
        assert_eq!(outlined.collision_boxes[0].left, area.left);

        let mut blocked = title();
        blocked.align_heading(Alignment::Left, frame, |_| TextStyle {
            fill: [255; 3],
            outline: Some(OutlineStyle {
                color: [0; 3],
                width: 3.0,
            }),
        });
        assert_eq!(blocked.best.runs[0].ink, ink);
        assert_eq!(blocked.style.fill, [0; 3]);
        blocked.align_heading(
            Alignment::Left,
            Frame {
                placed: &[rect(15.0, 20.0, 45.0, 50.0)],
                ..frame
            },
            plain,
        );
        assert_eq!(blocked.collision_boxes, [ink]);

        let mut displaced = title();
        displaced.best.shift(0.0, 34.0);
        displaced.align_heading(Alignment::Left, frame, plain);
        assert_eq!(displaced.best.runs[0].ink.left, ink.left);

        let mut wrapped = title();
        wrapped.best.runs.push(displaced.best.runs.remove(0));
        wrapped.best.collision.push(displaced.best.collision[0]);
        wrapped.align_heading(Alignment::Right, frame, plain);
        assert_eq!(wrapped.best.runs[0].ink, ink);
        assert_eq!(wrapped.best.runs[1].ink.left, ink.left);

        let split = SourceMeasurement {
            slots: vec![area, rect(200.0, 30.0, 230.0, 60.0)],
            ..info.clone()
        };
        let mut pane = title();
        pane.align_heading(
            Alignment::Right,
            Frame {
                info: &split,
                ..frame
            },
            plain,
        );
        assert_eq!(pane.best.runs[0].ink, ink);
    }
}
