use super::flow::Flow;
use super::layout::{horizontal_lines, layout, Candidate};
use super::{
    contains, overlap_sum, rect, union, DirectWriteMetrics, Direction, LayoutHint, LayoutKind,
    Rect, SourceMeasurement,
};

const SPILL_STEPS: [f32; 5] = [0.5, 1.0, 2.0, 3.0, 4.0];

#[derive(Clone, Copy)]
pub(super) struct Frame<'a> {
    pub info: &'a SourceMeasurement,
    pub model_box: Rect,
    pub floor: f32,
    pub hard_floor: f32,
    pub cap: f32,
    pub placed: &'a [Rect],
    pub photo_bounds: Rect,
}

impl Frame<'_> {
    pub fn choose(
        self,
        metrics: &mut DirectWriteMetrics,
        flow: &Flow,
    ) -> Result<Candidate, String> {
        let top = self.info.shared_top();
        if flow.stackable
            && (top.is_some()
                || (flow.hint == LayoutHint::Strip && self.info.direction == Direction::Vertical))
        {
            if let Some(pair) = self.parallel_columns(metrics, flow)? {
                return Ok(pair);
            }
        }
        if let Some(top) = top {
            let top = super::expanded(top, -0.05 * top.width().min(top.height()));
            let pane = SourceMeasurement {
                extent: top,
                direction: Direction::Horizontal,
                slots: vec![],
                ..self.info.clone()
            };
            return Frame {
                info: &pane,
                model_box: top,
                ..self
            }
            .choose(metrics, flow);
        }
        if let [left, right] = self.info.slots.as_slice() {
            if self.info.direction == Direction::Horizontal
                && left.right < right.left
                && left.bottom > right.top
            {
                return self.panels(metrics, flow, *left, *right);
            }
        }
        let info = self.info;
        let bounds = self.safe_bounds();
        let candidates = self.options(flow);
        let score = |candidate: &Candidate| score(candidate, info);
        let fit = self.largest(metrics, flow, &candidates, self.floor, self.cap)?;
        if let Some(contour) = follow_contour(
            metrics,
            flow,
            info,
            self.floor,
            self.cap,
            self.placed,
            bounds,
        )? {
            if fit
                .as_ref()
                .is_none_or(|best| score(best) < contour.size * 1.5)
            {
                return Ok(contour);
            }
        }
        if let Some(best) = fit {
            if let Some(preferred) = self.preferred_breaks(metrics, flow, &candidates, &best)? {
                return Ok(preferred);
            }
            return Ok(best);
        }
        let small_print =
            self.cap < self.floor * 0.90 && (self.info.slots.len() >= 2 || flow.lines.len() >= 2);
        let inside_first = flow.hint == LayoutHint::Bubble || small_print;
        if !inside_first {
            if let Some(best) = self.spill(metrics, flow, self.floor, true)? {
                return Ok(best);
            }
        }
        if let Some(best) = self.largest(metrics, flow, &candidates, self.hard_floor, self.floor)? {
            return Ok(best);
        }
        if flow.hint == LayoutHint::Bubble {
            let full = [(self.info.extent, LayoutKind::Horizontal)];
            if let Some(best) = self.largest(metrics, flow, &full, self.hard_floor, self.floor)? {
                return Ok(best);
            }
            if self.info.extent.height() < 2.5 * self.floor {
                if let Some(best) = self.spill(metrics, flow, self.floor, true)? {
                    return Ok(best);
                }
            }
        }
        if small_print || (self.info.slots.len() >= 2 && self.cap < self.floor) {
            if let Some(best) = self.compact(metrics, flow, false)? {
                return Ok(best);
            }
        }
        if let Some(best) = self.spill(metrics, flow, self.hard_floor, true)? {
            return Ok(best);
        }
        if flow.keep_axis() {
            if let Some(best) = self.spill(metrics, flow, self.hard_floor, false)? {
                return Ok(best);
            }
        }
        if let Some(best) = self.compact(metrics, flow, true)? {
            return Ok(best);
        }
        self.last_resort(metrics, flow, &candidates)
    }

    fn preferred_breaks(
        self,
        metrics: &mut DirectWriteMetrics,
        flow: &Flow,
        candidates: &[(Rect, LayoutKind)],
        best: &Candidate,
    ) -> Result<Option<Candidate>, String> {
        let single_heading = flow.hint == LayoutHint::Heading
            && flow.lines.len() == 1
            && self.info.slots.len() <= 1
            && self.info.extent.width() > 2.0 * self.info.extent.height();
        if !matches!(
            flow.hint,
            LayoutHint::Heading | LayoutHint::Center | LayoutHint::Strip | LayoutHint::Bubble
        ) || (flow.hint == LayoutHint::Strip && best.runs.len() == 1)
            || (!single_heading && !(2..=4).contains(&flow.lines.len()))
            || best.runs.len().abs_diff(flow.lines.len()) > 1
            || self.info.direction != Direction::Horizontal
            || best
                .runs
                .iter()
                .map(|r| r.text.as_str())
                .eq(flow.lines.iter().copied())
        {
            return Ok(None);
        }
        let low = (best.size * 0.84).max(self.floor);
        let mut result = None;
        for &(area, kind) in candidates {
            if kind != LayoutKind::Horizontal {
                continue;
            }
            if let Some(candidate) = bisect(metrics, low, best.size, |metrics, size| {
                Ok(
                    horizontal_lines(metrics, flow, self.info, area, size, &flow.lines)?
                        .filter(|c| c.runs.iter().all(|r| contains(area, r.ink)))
                        .and_then(|c| {
                            c.settled(self.info, area, self.placed, self.safe_bounds(), true)
                        }),
                )
            })? {
                if result
                    .as_ref()
                    .is_none_or(|c: &Candidate| c.size < candidate.size)
                {
                    result = Some(candidate);
                }
            }
        }
        Ok(result)
    }

    fn largest(
        self,
        metrics: &mut DirectWriteMetrics,
        flow: &Flow,
        candidates: &[(Rect, LayoutKind)],
        lo: f32,
        hi: f32,
    ) -> Result<Option<Candidate>, String> {
        if hi < lo {
            return Ok(None);
        }
        let mut free = Vec::new();
        let safe = self.safe_bounds();
        for &(region, kind) in candidates {
            let make = |metrics: &mut DirectWriteMetrics, size| {
                layout(
                    metrics,
                    flow,
                    &flow.lines,
                    self.info,
                    (region, kind),
                    size,
                    true,
                )
            };
            let settle = |candidate: Candidate| {
                let pinned = flow.keep_axis() || region.width() > 4.0 * candidate.size;
                candidate.settled(self.info, region, self.placed, safe, pinned)
            };
            let Some(candidate) = bisect(metrics, lo, hi, make)? else {
                continue;
            };
            let high = candidate.size;
            if let Some(candidate) = settle(candidate) {
                free.push(candidate);
            } else if let Some(candidate) = bisect(metrics, lo, high, |metrics, size| {
                Ok(make(metrics, size)?.and_then(settle))
            })? {
                free.push(candidate);
            }
        }
        Ok(free.into_iter().max_by(|a, b| {
            score(a, self.info)
                .total_cmp(&score(b, self.info))
                .then_with(|| (a.kind == LayoutKind::Lines).cmp(&(b.kind == LayoutKind::Lines)))
        }))
    }

    fn parallel_columns(
        self,
        metrics: &mut DirectWriteMetrics,
        flow: &Flow,
    ) -> Result<Option<Candidate>, String> {
        let Frame {
            info,
            cap,
            hard_floor: floor,
            placed,
            photo_bounds,
            ..
        } = self;
        let [a, b] = info.slots.as_slice() else {
            return Ok(None);
        };
        if flow.lines.len() == 1
            && (a.top - b.top).abs() <= info.glyph_size
            && info.shared_top().is_none()
        {
            return Ok(None);
        }
        let width = cap.min(a.width().min(b.width()) * 0.9);
        if width < floor || a.height().min(b.height()) < info.extent.height() * 0.26 {
            return Ok(None);
        }
        let Some((first, second)) = flow.partition(a.height() / (a.height() + b.height())) else {
            return Ok(None);
        };
        bisect(metrics, floor, width, |metrics, size| {
            Ok(layout(
                metrics,
                flow,
                &[first, second],
                info,
                (info.extent, LayoutKind::Lines),
                size,
                true,
            )?
            .and_then(|c| c.settled(info, info.extent, placed, photo_bounds, true)))
        })
    }

    fn panels(
        self,
        metrics: &mut DirectWriteMetrics,
        flow: &Flow,
        left: Rect,
        right: Rect,
    ) -> Result<Candidate, String> {
        let panel = |metrics: &mut DirectWriteMetrics, fragment: &str, bounds: Rect, limit: f32| {
            let pane = SourceMeasurement {
                extent: bounds,
                slots: vec![],
                ..self.info.clone()
            };
            let part = Flow::new(metrics, fragment, LayoutHint::Center)?;
            let mut safe = self.photo_bounds;
            if bounds == left {
                safe.right = safe.right.min(left.right);
            } else {
                safe.left = safe.left.max(right.left);
            }
            let floor = if flow.hint == LayoutHint::Bubble {
                self.hard_floor
            } else {
                self.floor
            };
            Frame {
                info: &pane,
                model_box: bounds,
                cap: limit,
                photo_bounds: safe,
                floor,
                ..self
            }
            .choose(metrics, &part)
        };
        let area = |b: Rect| b.width() * b.height();
        let dialogue =
            flow.hint == LayoutHint::Bubble && self.info.extent.height() > self.info.extent.width();
        let (start, end) = if dialogue {
            (right, left)
        } else {
            (left, right)
        };
        let ratio = area(start) / (area(start) + area(end));
        let split = match flow.lines.as_slice() {
            [a, b] if dialogue => Some((*a, *b)),
            _ => flow.partition(ratio),
        };
        let Some((a, b)) = split else {
            return panel(
                metrics,
                &flow.text,
                if ratio >= 0.5 { start } else { end },
                self.cap,
            );
        };
        let mut first = panel(metrics, a, start, self.cap)?;
        let mut second = panel(metrics, b, end, self.cap)?;
        let common = 1.12 * first.size.min(second.size);
        if first.size > common {
            first = panel(metrics, a, start, common)?;
        }
        if second.size > common {
            second = panel(metrics, b, end, common)?;
        }
        first.runs.extend(second.runs);
        first.collision.extend(second.collision);
        first.size = first.size.min(second.size);
        first.overflow |= second.overflow;
        first.kind = LayoutKind::Lines;
        Ok(first)
    }

    fn options(self, flow: &Flow) -> Vec<(Rect, LayoutKind)> {
        let Frame {
            info,
            model_box,
            floor,
            ..
        } = self;
        let hint = flow.hint;
        let mut regions = vec![info.extent];
        if info.angle_degrees == 0.0 {
            let mut expanded = union(info.extent, model_box);
            if info.direction == Direction::Horizontal
                && info.slots.len() == 1
                && info.extent.width() >= 0.70 * model_box.width()
            {
                let margin = info.glyph_size * 0.15;
                if model_box.height() > 1.5 * info.extent.height() {
                    expanded.top = expanded.top.max(info.extent.top - margin);
                    expanded.bottom = expanded.bottom.min(info.extent.bottom + margin);
                }
                if model_box.left <= self.photo_bounds.left + margin {
                    expanded.left = expanded.left.max(info.extent.left - margin);
                }
                if model_box.right >= self.photo_bounds.right - margin {
                    expanded.right = expanded.right.min(info.extent.right + margin);
                }
            }
            if matches!(hint, LayoutHint::Heading | LayoutHint::Center)
                && info.direction == Direction::Horizontal
                && info.extent.width() > model_box.width() * 0.82
            {
                expanded.left = info.extent.left;
                expanded.right = info.extent.right;
            }
            if expanded != info.extent {
                regions.push(expanded);
            }
        }
        if (info.direction == Direction::Vertical && !flow.stackable) || hint == LayoutHint::Bubble
        {
            if hint == LayoutHint::Bubble
                && !flow.stackable
                && regions.len() > 1
                && info.extent.width() > model_box.width() * 0.76
                && info.extent.height() > model_box.height() * 0.76
            {
                regions.truncate(1);
            }
            for region in &mut regions {
                let dx = (region.width() * 0.07).min(floor);
                let dy = (region.height() * 0.06).min(floor);
                *region = rect(
                    region.left + dx,
                    region.top + dy,
                    region.right - dx,
                    region.bottom - dy,
                );
            }
        }

        let vertical = info.direction == Direction::Vertical;
        let same_lines = flow.lines.len() == info.slots.len() && !flow.lines.is_empty();
        let mut result = Vec::new();
        for region in regions {
            result.push((region, LayoutKind::Horizontal));
            if flow.indent == 0.0
                && ((same_lines && (!vertical || flow.stackable))
                    || (!vertical && info.slots.len() >= 2))
            {
                result.push((region, LayoutKind::Lines));
            }
            if vertical && flow.stackable {
                result.push((region, LayoutKind::Vertical));
            }
        }
        result
    }

    fn safe_bounds(self) -> Rect {
        let Frame {
            info,
            model_box,
            floor,
            photo_bounds,
            ..
        } = self;
        if info.angle_degrees != 0.0 && model_box.width().min(model_box.height()) > 4.0 * floor {
            let border = 0.25 * floor;
            rect(
                (model_box.left - border).max(photo_bounds.left),
                (model_box.top - border).max(photo_bounds.top),
                (model_box.right + border).min(photo_bounds.right),
                (model_box.bottom + border).min(photo_bounds.bottom),
            )
        } else {
            photo_bounds
        }
    }

    fn spill(
        self,
        metrics: &mut DirectWriteMetrics,
        flow: &Flow,
        size: f32,
        keep_axis: bool,
    ) -> Result<Option<Candidate>, String> {
        let Frame {
            info,
            model_box,
            placed,
            photo_bounds,
            ..
        } = self;
        let lines = &flow.lines;
        let tilted = info.angle_degrees != 0.0;
        if tilted
            && info.angle_degrees.abs() < 45.0
            && info.slots.len() == 1
            && flow.hint == LayoutHint::Auto
            && info.extent.width() > 8.0 * size
            && info.extent.height() > size
        {
            return Ok(None);
        }
        let base = if tilted {
            info.extent
        } else {
            union(info.extent, model_box)
        };
        let mut kinds = vec![LayoutKind::Horizontal];
        if info.direction == Direction::Vertical && flow.stackable {
            kinds.push(LayoutKind::Vertical);
        }
        for step in SPILL_STEPS {
            let margin = size * step;
            let mut region = if tilted {
                rect(
                    base.left - margin,
                    base.top - margin,
                    base.right + margin,
                    base.bottom + margin,
                )
            } else {
                rect(
                    (base.left - margin).max(photo_bounds.left),
                    (base.top - margin).max(photo_bounds.top),
                    (base.right + margin).min(photo_bounds.right),
                    (base.bottom + margin).min(photo_bounds.bottom),
                )
            };
            if !tilted && keep_axis && flow.keep_axis() {
                if flow.hint == LayoutHint::Right {
                    region.right = base.right;
                } else {
                    region.left = base.left;
                }
            }
            let mut spread = Vec::new();
            for &kind in &kinds {
                if let Some(candidate) =
                    layout(metrics, flow, lines, info, (region, kind), size, true)?.and_then(|c| {
                        c.settled(
                            info,
                            region,
                            placed,
                            photo_bounds,
                            keep_axis && flow.keep_axis(),
                        )
                    })
                {
                    spread.push(candidate);
                }
            }
            if let Some(best) = spread
                .into_iter()
                .max_by(|a, b| score(a, info).total_cmp(&score(b, info)))
            {
                return Ok(Some(best));
            }
        }
        Ok(None)
    }

    fn compact(
        self,
        metrics: &mut DirectWriteMetrics,
        flow: &Flow,
        widen: bool,
    ) -> Result<Option<Candidate>, String> {
        let Frame {
            info,
            model_box,
            hard_floor: size,
            photo_bounds,
            placed,
            ..
        } = self;
        if info.direction != Direction::Horizontal
            || info.angle_degrees.abs() > 30.0
            || info.extent.width() < 3.0 * size
            || (info.slots.len() <= 1 && model_box.height() < 1.8 * size)
        {
            return Ok(None);
        }
        let base = if info.angle_degrees == 0.0 {
            union(info.extent, model_box)
        } else {
            info.extent
        };
        let mut arena = super::expanded(base, self.floor * 4.0);
        if info.angle_degrees == 0.0 {
            arena.left = arena.left.max(photo_bounds.left);
            arena.right = arena.right.min(photo_bounds.right);
            arena.top = arena.top.max(photo_bounds.top);
            arena.bottom = arena.bottom.min(photo_bounds.bottom);
        }
        let cy = (base.top + base.bottom) * 0.5;
        let mut result = None;
        let mut best_excess = f32::INFINITY;
        for steps in [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0] {
            if !widen && steps > 2.0 {
                break;
            }
            let w = (base.width() + size * steps).min(arena.width());
            let left = if flow.hint == LayoutHint::Right {
                base.right - w
            } else if flow.keep_axis() {
                base.left
            } else {
                (base.left + base.right - w) * 0.5
            };
            let x = left.max(arena.left).min(arena.right - w);
            let row = rect(x, cy, x + w, cy);
            let Some(lines) = flow.wrap(w / size, false) else {
                continue;
            };
            let Some(c) = horizontal_lines(metrics, flow, info, row, size, &lines)? else {
                continue;
            };
            let Some(ink) = c.collision.iter().copied().reduce(union) else {
                continue;
            };
            if ink.width() > arena.width() || ink.height() > arena.height() {
                continue;
            }
            let excess =
                (ink.width() - base.width()).max(0.0) + (ink.height() - base.height()).max(0.0);
            if excess >= best_excess {
                continue;
            }
            if let Some(best) = c.settled(info, arena, placed, photo_bounds, !widen) {
                result = Some(best);
                best_excess = excess;
            }
        }
        Ok(result)
    }

    fn last_resort(
        self,
        metrics: &mut DirectWriteMetrics,
        flow: &Flow,
        tried: &[(Rect, LayoutKind)],
    ) -> Result<Candidate, String> {
        let Frame {
            info,
            model_box,
            hard_floor,
            placed,
            photo_bounds,
            ..
        } = self;
        let score = |candidate: &Candidate| score(candidate, info);
        let lines = &flow.lines;
        let mut fallback = Vec::new();
        for &(region, kind) in tried {
            if let Some(candidate) = layout(
                metrics,
                flow,
                lines,
                info,
                (region, kind),
                hard_floor,
                false,
            )? {
                if kind == LayoutKind::Lines
                    && candidate.overflow
                    && info.direction == Direction::Horizontal
                    && (info.angle_degrees == 0.0 || info.slots.len() > 1)
                {
                    continue;
                }
                fallback.push(candidate);
            }
        }
        let rescue = info.angle_degrees == 0.0
            && info.direction == Direction::Horizontal
            && fallback.iter().all(|candidate| candidate.overflow);
        if rescue {
            let base = union(info.extent, model_box);
            let margin = hard_floor * 0.5;
            let expanded = rect(
                (base.left - margin).max(photo_bounds.left),
                (base.top - margin).max(photo_bounds.top),
                (base.right + margin).min(photo_bounds.right),
                (base.bottom + margin).min(photo_bounds.bottom),
            );
            if let Some(candidate) = layout(
                metrics,
                flow,
                lines,
                info,
                (expanded, LayoutKind::Horizontal),
                hard_floor,
                false,
            )? {
                fallback.push(candidate);
            }
        }
        let span = |candidate: &Candidate| {
            let (top, bottom) = candidate
                .runs
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(top, bottom), run| {
                    (top.min(run.ink.top), bottom.max(run.ink.bottom))
                });
            bottom - top
        };
        fallback
            .into_iter()
            .map(|mut candidate| {
                let boxes = candidate.boxes(info);
                if let Some(ink) = boxes.iter().copied().reduce(union) {
                    let dx = (photo_bounds.left - ink.left).max(0.0)
                        + (photo_bounds.right - ink.right).min(0.0);
                    let dy = (photo_bounds.top - ink.top).max(0.0)
                        + (photo_bounds.bottom - ink.bottom).min(0.0);
                    if dx != 0.0 || dy != 0.0 {
                        let (s, c) = info.angle_degrees.to_radians().sin_cos();
                        candidate.shift(dx * c + dy * s, dy * c - dx * s);
                    }
                }
                let boxes = candidate.boxes(info);
                let cropped = boxes.iter().any(|&b| !contains(photo_bounds, b));
                (candidate, cropped, overlap_sum(&boxes, placed))
            })
            .min_by(|(a, a_cropped, a_overlap), (b, b_cropped, b_overlap)| {
                a_cropped
                    .cmp(b_cropped)
                    .then_with(|| a_overlap.total_cmp(b_overlap))
                    .then_with(|| a.overflow.cmp(&b.overflow))
                    .then_with(|| score(b).total_cmp(&score(a)))
                    .then_with(|| {
                        if rescue {
                            (b.kind == LayoutKind::Horizontal)
                                .cmp(&(a.kind == LayoutKind::Horizontal))
                                .then_with(|| span(a).total_cmp(&span(b)))
                        } else {
                            (b.kind == LayoutKind::Lines).cmp(&(a.kind == LayoutKind::Lines))
                        }
                    })
            })
            .map(|(candidate, _, _)| candidate)
            .ok_or_else(|| "photo translation has no drawable text".into())
    }
}

fn follow_contour(
    metrics: &mut DirectWriteMetrics,
    flow: &Flow,
    info: &SourceMeasurement,
    floor: f32,
    cap: f32,
    placed: &[Rect],
    safe: Rect,
) -> Result<Option<Candidate>, String> {
    let n = info.slots.len();
    if !(4..=24).contains(&n)
        || info.direction != Direction::Horizontal
        || cap < floor
        || flow.indent != 0.0
        || !matches!(
            flow.hint,
            LayoutHint::Auto | LayoutHint::Left | LayoutHint::Right
        )
    {
        return Ok(None);
    }
    let area = info.extent;
    let threshold = (area.width() * 0.16).max(info.glyph_size * 0.65);
    if info.slots[..n - 1]
        .iter()
        .filter(|s| area.width() - s.width() > threshold)
        .count()
        < 2
    {
        return Ok(None);
    }
    let mut best = None;
    let mut lower = floor;
    for count in (n - n / 3)..=(n * 3 / 2 + 2).min(24) {
        let pitch = area.height() / count as f32;
        let upper = cap.min(pitch / 1.08);
        if upper < lower {
            break;
        }
        let mut slots = Vec::with_capacity(count);
        for i in 0..count {
            let top = area.top + pitch * i as f32;
            let mut band = rect(area.left, top, area.right, top + pitch);
            for s in &info.slots {
                if s.bottom > band.top + pitch * 0.12 && s.top < band.bottom - pitch * 0.12 {
                    band.left = band.left.max(s.left);
                    band.right = band.right.min(s.right);
                }
            }
            slots.push(band);
        }
        let guide = SourceMeasurement {
            slots,
            ..info.clone()
        };
        if let Some(candidate) = bisect(metrics, lower, upper, |metrics, size| {
            Ok(layout(
                metrics,
                flow,
                &[],
                &guide,
                (area, LayoutKind::Lines),
                size,
                true,
            )?
            .and_then(|c| c.settled(info, area, placed, safe, true)))
        })? {
            if best.is_none() || candidate.size > lower + 0.05 {
                lower = candidate.size;
                best = Some(candidate);
            }
        }
    }
    Ok(best)
}

fn score(candidate: &Candidate, info: &SourceMeasurement) -> f32 {
    let vertical = candidate.kind == LayoutKind::Vertical
        || (candidate.kind == LayoutKind::Lines && info.direction == Direction::Vertical);
    let mut quality = 1.0;
    if !vertical && candidate.runs.len() >= 2 {
        let max_width = candidate
            .runs
            .iter()
            .map(|r| r.ink.width())
            .fold(0.0_f32, f32::max);
        if candidate.runs.last().unwrap().ink.width() < 0.35 * max_width {
            quality *= 0.91;
        }
        if candidate.kind == LayoutKind::Lines {
            quality *= if info.slots.len() == 2 && info.extent.width() > 1.5 * info.extent.height()
            {
                1.3
            } else {
                1.09
            };
        }
    }
    candidate.size
        * quality
        * if vertical == (info.direction == Direction::Vertical) {
            1.0
        } else {
            0.85
        }
}

fn bisect(
    metrics: &mut DirectWriteMetrics,
    mut lo: f32,
    mut hi: f32,
    mut make: impl FnMut(&mut DirectWriteMetrics, f32) -> Result<Option<Candidate>, String>,
) -> Result<Option<Candidate>, String> {
    let Some(mut best) = make(metrics, lo)? else {
        return Ok(None);
    };
    if let Some(candidate) = make(metrics, hi)? {
        return Ok(Some(candidate));
    }
    for _ in 0..12 {
        let mid = (lo + hi) / 2.0;
        if let Some(candidate) = make(metrics, mid)? {
            lo = mid;
            best = candidate;
        } else {
            hi = mid;
        }
        if hi - lo < 0.05 {
            break;
        }
    }
    Ok(Some(best))
}
